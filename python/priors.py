# helper class for coding priors

class Priors():
    def __init__(self, data_filename=""):
        """
        data_filename: if set, will load priors from a CSV file
        """
        self._priors = dict()
        if data_filename != "":
            self.load(data_filename)
        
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
        
    def load(self, filename):
        """
        Loading priors from a CSV filename, formatted with following columns: trait, level, action, value
        """
        import pandas as pd
        data = pd.read_csv(filename)
        # sanity check
        assert (sum(data.columns == ["trait", "level", "action", "value"]) == 4), "data file poorly formatted, expects columns:  trait, level, action, value"
        for _, r in data.iterrows():
            self.add(r['trait'], r['level'], {r['action']: r['value']})
