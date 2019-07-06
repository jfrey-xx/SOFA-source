# helper class for coding priors

class Priors():
    def __init__(self):
        self._priors = dict()
        
    def add(self, trait, level, expected_values):
        """
        Adding a prior for a "level" within "trait".
        expected_values: a dict with as key the possible actions and as values the expected observations. Will overwrite any previous expected_values for a specific combination
        """
        # adding new trait
        if not trait in self._priors:
            self._priors[trait] = dict()
        if not level in self._priors[trait]:
            self._priors[trait][level] = dict()
        self._priors[trait][level].update(expected_values)
        
    def get(self, trait, level, action):
        """
        Retrieve expected value for set of trait/level/action, None if there was no info about it.
        """
        if trait in self._priors:
            if level in self._priors[trait]:
                if action in self._priors[trait][level]:
                    return self._priors[trait][level][action]
        return None