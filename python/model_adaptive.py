from model import Model
import numpy as np

# https://stackoverflow.com/a/38250088
def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0) 
    
    
class ModelAdaptive(Model):
    """
    Take into consideration priors about actions and observations, i.e. what is the mean outcome of each action. Will select more likely action leading to highest outcome.
    Note: the values for priors and observations should be from the same units in order for the various "strengths" to make sense
    TODO: add parameter to chosse the criteria for selecting action (e.g. max or min)
    """
    
    def __init__(self, priors, *args, **kwargs):  # used: priors_strength=1, observations_strength=1
        """
        priors: Prior object, will fetch frmom it expected mean outcome for each action. If no given priors, will defalut to same proba for all actions for the first observations. Init will fail if there is no prior for each trait/level/action of the subject. Note: average priors among actions if several of them are available.
        optional parameters:
            priors_strength=1: positive float, up to which point the priors will take precedence over observations. 0: disable priors, init with same proba for all actions -- or with observations_default if given
            observations_strength=1: float: positive: with each iteration the action with highest outcome will be more likely to be picked. 0: observation will have the same weight all along. -1: disable observations.
            observations_default: a float, will be used to init first observations in case no priors are given. None (default): first observations will be 1 divided by number of actions
        """
        # TODO: less hackish way to get both named parameters and variable parameters in python2
        if "priors_strength" in kwargs:
            priors_strength = kwargs["priors_strength"]
            kwargs.pop("priors_strength")
        else:
            priors_strength = 1
        if "observations_strength" in kwargs:
            observations_strength = kwargs["observations_strength"]
            kwargs.pop("observations_strength")
        else:
            observations_strength = 1
        if "observations_default" in kwargs:
            observations_default = kwargs["observations_default"]
            kwargs.pop("observations_default")
        else:
            observations_default = None
        # default name    
        if "name" not in kwargs:
            kwargs["name"] = "ModelAdaptive"
        super(ModelAdaptive, self).__init__(*args, **kwargs)
        # observations will be held in dict and init with priors, if any, or equal proba
        self._obs = dict()
        if priors is not None and priors_strength > 0:
            # priors will be used, init them
            self._initPriors(priors)
            print("Looaded priors: " + str(self._priors))
            # update priors with weight, init obs with priors%
            for a in self.getActions():
                self._obs[a] = self._priors[a]
                self._priors[a] *= priors_strength
        else:
            self._priors = None
            # init first observation for all actions
            if observations_default is None:
                observations_default = 1./len(self.getActions())
            for a in self.getActions():
                self._obs[a] = np.array(float(observations_default))
        self._observations_strength = observations_strength
        self._nb_obs=0

    def _initPriors(self, priors):
        """
        "Flatten" a Priors object into a dict of expected values for each possible actions.
        """
        self._priors = dict()
        # average action expected values over available infos
        for a in self.getActions():
            evalues = []
            # retrieve subject's info, iterate over traits
            infos = self.getSubject().getInfos()
            for trait in infos.keys():            
                level = infos[trait]
                evalue = priors.get(trait, level, a)
                if evalue != None:
                    evalues.append(evalue)
            assert (len(evalues) > 0), "There was no prior for action [%s]" % a
            self._priors[a] = float(np.mean(evalues))
        
    def tick(self):
        actions = self.getActions()
        w = np.zeros((len(actions), 1))
        for i in range(len(actions)):
            a = actions[i]
            if self._priors is not None:
                w[i] = self._priors[a]
            # evidence strength grows over time if option set
            if self._observations_strength > 0:
                obs_weight = (self._nb_obs + 1) * self._observations_strength
            else:
                # in case observations_strength == 0, will never change, if negative obs will never be updated below -- caveat: sligthly more weight than expected on priors
                obs_weight = 1
            w[i] += np.mean(self._obs[a]) * obs_weight

        # choose action using softmax, transform to cumulative proba to draw an index
        ws = np.cumsum(softmax(w))
        # draw a numbre, retrieve index corresponding to action
        r = self.getRandomState().rand()
        action = actions[np.nonzero(r < ws)][0]
        # draw observation
        obs = self.getSubject()(action)
        # if option set, add it to list
        if self._observations_strength >= 0:
            self._obs[action] = np.append(self._obs[action], obs)
        # increase weight for next run
        self._nb_obs += 1
        return action, obs
