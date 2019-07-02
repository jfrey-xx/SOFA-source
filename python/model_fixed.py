from model import Model

class ModelFixed(Model):
    """
    The stupbornest of all models.
    """
    
    def __init__(self, select_action, *args, **kwargs):
        """
        select_action: will always select this action
        """
        super(ModelFixed, self).__init__(*args, name="ModelFixed"+"-"+str(select_action), **kwargs)
        self._the_action = select_action
    
    def tick(self):
        # draw observation
        obs = self.getSubject()(self._the_action)
        return self._the_action, obs