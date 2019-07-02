from model import Model

class ModelRandom(Model):
    """
    The stupidest of all models.
    """
    
    def __init__(self, *args, **kwargs):
        super(ModelRandom, self).__init__(*args, name="ModelRandom", **kwargs)

    
    def tick(self):
        # draw a random actions
        actions = self.getActions()
        action = actions[self.getRandomState().randint(0, len(actions))]
        # draw observation
        obs = self.getSubject()(action)
        return action, obs