# -*- coding: utf-8 -*-

# CLasses to handle subjects

import pandas as pd

class VirtualSubjects():
    """
    Will be creating "virtual" subjects, aggregating traits (e.g. low performance with high anxiety).
    """
    def __init__(self, data, trait_explicit, trait_secret, action="adapt", observation="avg_perf_centered"):
        """
        data: pandas data frame containing info about participants and performances.
        trait_explicit, trait_secret: in order to test model we have "explicit" traits (known by the model) and "secret" traits (unknown by the model, but that should be of importance and that will be used to group participants).
        action: the column grouping participants between conditions during the experiment, that codes the possible "actions" of a model
        observation: the column that will be used to draw observations after an action is performed, i.e. the criteria used to assess the models
        """
        self._data = data
        self.trait_explicit = trait_explicit
        self._trait_secret = trait_secret
        self._action = action
        self._observation = observation
        
        # merging levels of the factors of interest in a new column
        self._data["factor"] = (self._data[trait_explicit].astype(str) + "-" + 
            self._data[trait_secret].astype(str)).astype("category")

        # grouping factors for subject
        self._factors = self._data.factor.cat.categories
        # how many subjects we got?    
        self.nb_subjects = self._factors.size        
        # how many virtual participants we could have
        self.nb_subjects_theory = len(pd.unique(self._data[trait_explicit])) * len(pd.unique(data[trait_secret]))

        # init and fill list of subjects, keeping only for each the data of interest        
        self._subjects = []
        for f in self._factors:
            # data for this virtual subject
            dat = self._data[self._data.factor == f]
            # keep only what is necessary
            dat = pd.DataFrame({"action": dat[action], "observation": dat[observation]})
            # ID of subject is index within virtuals
            s_id = self._factors.searchsorted(f)
            self._subjects.append(Subject(dat, s_id))
        
    def __getitem__(self, ID):
        """ select one of the subjects """
        assert(ID >= 0 and ID < self.nb_subjects)
        return self._subjects[ID]
    
    def getSubjectName(self, ID):
        """
        Return a name corresponding to subject ID, built from variables of interest and groups.
        Note: separate function here because this name sligthly breaks 4th wall with models
        """
        assert(ID >= 0 and ID < self.nb_subjects)
        return self.trait_explicit + "-" + self._trait_secret + "::" + self._factors[ID]
        
class Subject():
    """
    Helper class to handle actions and observations related to a (virtual) subject
    """
    
    def __init__(self, data, ID):
        """
        data: panda data frame with two colums, "action" and "observation"
        ID: a number representing the participant
        """
        self._data = data
        self.ID = ID
        
    def __call__(self, action):
        """
        randomely draw an observation corresponding to "action", which should belong to the factor of the "action" column in the data frame passed during init
        """
        # TODO: implement
        return 3