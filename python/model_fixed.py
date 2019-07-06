from model import Model

class ModelFixed(Model):
    """
    The stupbornest of all models.
    """
    
    def __init__(self, select_action, *args, **kwargs):
        """
        select_action: will always select this action
        """
        # default name    
        if "name" not in kwargs:
            kwargs["name"] = "ModelFixed"+"-"+str(select_action)
        super(ModelFixed, self).__init__(*args, **kwargs)
        self._the_action = select_action
    
    def tick(self):
        # draw observation
        obs = self.getSubject()(self._the_action)
        return self._the_action, obs