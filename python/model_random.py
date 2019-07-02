from model import Model

class ModelRandom(Model):
    """
    The stupidest of all models.
    """
    
    def __init__(self, subject):
        super(ModelRandom, self).__init__(subject, "ModelRandom")

    
    def tick(self):
        print(self.getName() + " is ticking")