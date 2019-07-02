
from abc import abstractmethod
 
class Model(object):
    """
    Abstract class to implement models.
    subject: an instance of Subject, to fetch observation from
    name: name of the model
    """
    def __init__(self, subject, name):
        self._subject = subject
        self.name = name
     
    @abstractmethod
    def tick(self):
        """
        To be called 
        Must be implemented by models, will take action and fetch one observation from subject to update state.
        """
        pass

    def getName(self):
        return self.name