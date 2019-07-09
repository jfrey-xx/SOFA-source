
from abc import abstractmethod
from numpy.random import RandomState # used as random genererator

# FIXME: due to current implementation (direct access to a subject), we trust the model not to try multiple observations / actions for each tick. Should enforce that.
class Model(object):
    """
    Abstract class to implement models.
    subject: an instance of Subject, to fetch observation from
    name: name of the model
    random_state: numpy.random.RandomState object that will be used as the random number generator to draw observations, None for random seed
    """
    def __init__(self, subject, name="GenericModel", random_state=None):
        self._subject = subject
        # retrieve possible actions for the model (a list of unique strings, len > 0)
        actions = subject.getActions()
        assert(len(actions) > 0)
        self._actions = actions
        self._name = name
        if (random_state is None):
            self._random_state = RandomState()
        else:
            self._random_state = random_state
     
    @abstractmethod
    def tick(self):
        """
        To be called 
        Must be implemented by models, will take action and fetch one observation from subject to update state, that will return to gether with selected action in a dict.
        """
        return ["noaction", 0]

    def getSubject(self):
        return self._subject
        
    def getName(self):
        return self._name
        
    def getActions(self):
        return self._actions
    
    def getRandomState(self):
        return self._random_state