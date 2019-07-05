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
    NB: eratz of Bayes inference, using some kind of expected value from a Dirichlet-like distribution 
    TODO: criteria from parameter (e.g. max or min)
    """
    
    def __init__(self, priors, *args, **kwargs):  # used: priors_strength=1, observations_strength=1
        """
        priors: a dict the size of the possible actions, expected mean outcome for each action. None: if no given priors, will defalut to same proba for all actions for the first observations.
        optional parameters:
            priors_strength=1: positive float, up to which point the priors will take precedence over observations. 0: disable priors, init with same proba for all actions.
            observations_strength=1: float: positive: with each iteration the action with highest outcome will be more likely to be picked. 0: observation will have the same weight all along. -1: disable observations.
        """
        # TODO: less hackish way to get both named parameters and variable parameters in python2
        if "priors_strength" in kwargs:
            priors_strength = kwargs["prior_strength"]
            kwargs.pop("priors_strength")
        else:
            priors_strength = 1
        if "observations_strength" in kwargs:
            observations_strength = kwargs["observations_strenght"]
            kwargs.pop("observations_strength")
        else:
            observations_strength = 1
        super(ModelAdaptive, self).__init__(*args, name="ModelAdaptive", **kwargs)
        # observations will be held in dict and init with priors, if any, or equal proba
        self._obs = dict()
        #data = np.zeros(1, dtype={'names':(actions), 'formats':(['f4'] * len(actions))})
        #self._obs = np.array(data)
        if priors is not None and priors_strength > 0:
            # some early check about priors
            assert(type(priors) == dict)
            assert(len(priors) == len(self.getActions()))
            self._priors = dict()
            # update priors with weight, init obs with priors
            for a in self.getActions():
                self._priors[a] = float(priors[a]) * priors_strength
                self._obs[a] = np.array(float(priors[a]))
        else:
            self._priors = None
            for a in self.getActions():  
                self._obs[a] = np.array(1./len(self.getActions()))
        self._observations_strength = observations_strength
        self._nb_obs=0

    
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
