# -*- coding: utf-8 -*-

# CLasses to handle subjects

import pandas as pd
from collections import OrderedDict


class VirtualSubjects():
    """
    Will be creating "virtual" subjects, aggregating traits (e.g. low performance with high anxiety).
    """
    def __init__(self, data, traits, action="adapt", observation="avg_perf_centered", random_state=None):
        """
        data: pandas data frame containing info about participants and performances.
        traits: list of strings, traits used to group subjets by exploring all the possible combinations of their levels
        action: the column grouping participants between conditions during the experiment, that codes the possible "actions" of a model
        observation: the column that will be used to draw observations after an action is performed, i.e. the criteria used to assess the models
        random_state: numpy.random.RandomState object that will be used as the random number generator to draw observations, None for random seed
        """
        self._data = data
        self.traits = traits
        self._action = action
        self._observation = observation
        
        # init random generator that will be shared among subjects
        self._random_state = random_state
        
        # merging levels of the factors of interest in a new column
        assert(len(traits) > 0)
        # we will be counting the number of possible combinations
        self.nb_subjects_theory = len(pd.unique(self._data[traits[0]]))
        
        self._data["factor"] = self._data[traits[0]].astype(str)
        for i in range(1, len(traits)):
            self._data["factor"] = self._data["factor"] + "-" + self._data[traits[i]].astype(str)
            self.nb_subjects_theory *= len(pd.unique(self._data[traits[i]]))
        self._data["factor"] = self._data["factor"].astype("category")

        # grouping factors for subject
        self._factors = self._data.factor.cat.categories
        # how many subjects we got?    
        self.nb_subjects = self._factors.size        

        # init and fill list of subjects, keeping only for each the data of interest        
        self._subjects = []
        for f in self._factors:
            # data for this virtual subject
            dat = self._data[self._data.factor == f]
            # build visible infos for subject -- only from the trait_explicit at the moment, consider that we only have one unique value
            infos = OrderedDict()
            for t in traits:
                infos.update({t: pd.unique(self._data[self._data.factor == f][t])[0]})            
            # keep only what is necessary
            dat = pd.DataFrame({"action": dat[action], "observation": dat[observation]})
            # ID of subject is index within virtuals
            s_id = self._factors.get_loc(f)
            self._subjects.append(Subject(dat, s_id, infos=infos, random_state = self._random_state))
        
    def __getitem__(self, ID):
        """ select one of the subjects """
        assert(ID >= 0 and ID < self.nb_subjects)
        return self._subjects[ID]
        
    def getActions(self):
        """
        Return a list of actions (each one coded by a string) that it is posible to take with this dataset.
        """
        actions = pd.unique(self._data[self._action])
        return actions
        
    def check(self):
        """
        Checking that virtual subjects cover all the possible combinations of traits, and that each virtual subject can propose all possible actions. Retrun true if everything is fine, false otherwise -- and print infos.
        """
        is_good = True
        if (self.nb_subjects != self.nb_subjects_theory):
            print("Number of virtual subjects (%i) differs from the number of categories that should be possible (%s)." % (self.nb_subjects, self.nb_subjects_theory))
            is_good = False
            
        # actions possible in theory
        actions = self.getActions()
        
        # check against all subjects
        for s in self._subjects:
            s_actions = pd.unique(s._data.action)
            if len(actions) is not len(s_actions):
                print("Not all actions are possible for subjects ID=%i (%s): %s instead of %s" %
                    (s.ID, self.getSubjectName(s.ID), s_actions, actions))
                is_good = False
            
        return is_good
        
class Subject():
    """
    Helper class to handle actions and observations related to a (virtual) subject
    """
    
    def __init__(self, data, ID, infos=OrderedDict(), random_state=None):
        """
        data: panda data frame with two colums, "action" and "observation"
        ID: a number representing the participant
        infos: a dictionary with key/values describing traits of the participants, that can be used later on to give priors to models. Note: use order of names not guaranteed before python 3.7 unless implementation such as OrderedDict is used.
        random_state: an object from numpy.random.RandomState to draw random numbers from
        """
        self._data = data
        self.ID = ID
        self._infos = infos
        self._random_state = random_state
        
    def __call__(self, action):
        """
        randomely draw an observation corresponding to "action", which should belong to the factor of the "action" column in the data frame passed during init
        """
        # fetch observations corresponding to action
        obss = self._data[self._data.action == action].observation       
        # will not go further if action does not exist
        assert(len(obss) > 0), "Subject " + str(self.ID) + ", could not retrieve any observation for action [" + str(action) + "]."
        # take out one -- pd.DataFrame.sample will not use "random_state" if kept to None
        obs = obss.sample(random_state = self._random_state)
        return float(obs)
    
    def getInfos(self):
        """
        Return a copy of the information about the subject, a dict of traits and their associated level.
        """
        return OrderedDict(self._infos)
        
    def getActions(self):
        """
        Return a list of actions (each one coded by a string) that it is posible to take with this dataset.
        """
        actions = pd.unique(self._data.action)
        return actions
        
    def getName(self):
        """
        Return a name corresponding traits and group, e.g. "g_extraversion-g_anxiety::low-high"
        """
        name = ""     
        if len(self._infos) > 0:
            traits = ""
            groups = ""
            # counting on either python >= 3.7 or OrderedDict to guarantee repeatability of ordered names
            traits += list(self._infos.keys())[0]
            groups += self._infos[list(self._infos.keys())[0]]
            for i in range(1, len(self._infos)):
                traits += "-" + list(self._infos.keys())[i]
                groups += "-" + self._infos[list(self._infos.keys())[i]]
            name = traits + "::" + groups
        return name
        
    def getSet(self):
        """
        Return traits, e.g. "g_extraversion-g_anxiety"
        """
        traits = ""
        if len(self._infos) > 0:
            traits += list(self._infos.keys())[0]
            for i in range(1, len(self._infos)):
                traits += "-" + list(self._infos.keys())[i]
        return traits
