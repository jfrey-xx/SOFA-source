#!/bin/python
# -*- coding: utf-8 -*-

# Simulating various adaptive models that will select bias over time during experiments.

import pandas as pd # your data frame in R
import numpy as np
from numpy.random import RandomState # used as random genererator
from collections import OrderedDict

from subjects import VirtualSubjects
from model_random import ModelRandom
from model_fixed import ModelFixed
from model_adaptive import ModelAdaptive
from priors import Priors

# location of the data file -- here as generated from data collection which previously occurred
# Note: in the data there should be columns with factors describing traits of interest, and a column "adapt" with factors describing the group -- and the bias that was applied.
# Note: no column should be named "factor", will be used to aggregate variables of interest
data_file = "../data/fusion.csv"

# where output should be saved to -- change export line at the end of the file to match compression filename
output_file = "../data/models_big.csv.bz2"

# each seed will correspond to an iteration
master_seed = 42
nb_seeds = 20

# how many runs per participants?
nb_runs = 100 # 18

# loading data
data = pd.read_csv(data_file)

# for the use of priors, we will select first session as "training"
data_train = pd.DataFrame(data[data['session'] == 1])
data_test = pd.DataFrame(data[data['session'] == 2])

# generate various sets of virtual subjects using combinations of explicit/secret traits.
# Note: changing set order will affect virtual subject order and observations will differ due to randomness
# TODO: handle more than one traits for each category
sets = [
    ["g_calib_reference", "g_extraversion"],
    ["g_calib_reference", "g_toughMindedness"],
    ["g_calib_reference", "g_selfControl"],
    ["g_extraversion", "g_anxiety"],
    ["g_extraversion", "g_toughMindedness"],
    ["g_extraversion", "g_independence"],
    ["g_anxiety", "g_toughMindedness"],
    ["g_anxiety", "g_independence"],
    ["g_anxiety", "g_selfControl"],
    ["g_toughMindedness", "g_independence"],
    ["g_toughMindedness", "g_selfControl"],
    ["g_independence", "g_selfControl"],
    ["g_selfControl", "g_competition_enjoyment"]
]

# column in dataset that corresponds to the action
action_name = "adapt"
# column in the dataset where observations of interest are held
observation_name = "avg_perf_centered"

# creating priors about various traits
priors = Priors()
# Note: it is possible to load instead a file, e.g.
#priors = Priors(data_filename="../data/priors_example.csv")
# those will be wrong on purpose
bad_priors = Priors()

# quick 'n dirty code to extract unique traits from sets
traits = []
for st in sets:
    for trait in st:
        if trait not in traits:
            traits.append(trait)
            
# for each traits we generate priors, using training dataset
for trait in traits:
    # go through each level of the trait
    for level in pd.unique(data_train[trait]):
        # retrieve all possible actions
        actions = pd.unique(data_train[data_train[trait] == level][action_name])
        # holder for these actions' obs
        actions_obs = np.zeros((len(actions),))
        for i in range(len(actions)):
            a = actions[i]
            # retrieve observation for that action of that level of that trait
            obss = data_train[(data_train[trait] == level) & (data_train[action_name] == a)][observation_name]
            # prior: mean of all
            actions_obs[i] = np.mean(obss)
            priors.add(trait, level, {a: actions_obs[i]})
        
        # for bad priors, we first sort actions, then revert the observations
        actions_ordered = actions[np.argsort(actions_obs)]
        obs_reverse = actions_obs[np.argsort(-actions_obs)]
        for i in range(len(actions_ordered)):
            a = actions_ordered[i]
            bad_priors.add(trait, level, {a: obs_reverse[i]})

print("Loaded priors: " + str(priors._priors))
print("Loaded *bad* priors: " + str(bad_priors._priors))

# default value for observations if we don't have priors: the grand mean of the first session
observations_default = np.mean(data_train[observation_name])

# models and their associated parameters, if any
models = [
    {"model": ModelRandom},
    {"model": ModelFixed, "args": ["noadapt"]},
    {"model": ModelFixed, "args": ["positive"]},
    {"model": ModelFixed, "args": ["negative"]},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive", "observations_strength": 2, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [priors], "kwargs": {"name": "ModelPriors", "observations_strength": -1, "priors_strength": 1000}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAntiPriors", "observations_strength": -1, "priors_strength": 1000}},
    {"model": ModelAdaptive, "args": [priors], "kwargs": {"name": "ModelAdaptive+Priors", "observations_strength": 2, "priors_strength": 10}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors", "observations_strength": 2, "priors_strength": 10}},
#]

# models to test effect of parameters
#models = [
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_priors-10", "observations_strength": 2, "priors_strength": 10}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_priors-0.1", "observations_strength": 2, "priors_strength": 0.1}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_priors-100", "observations_strength": 2, "priors_strength": 100}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_priors-50", "observations_strength": 2, "priors_strength": 50}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_priors-200", "observations_strength": 2, "priors_strength": 200}},

    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-0.25", "observations_strength": 0.25, "priors_strength": 10}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-0.5", "observations_strength": 0.5, "priors_strength": 10}},
   {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-1", "observations_strength": 1, "priors_strength": 10}},
   {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-2", "observations_strength": 2, "priors_strength": 10}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-4", "observations_strength": 4, "priors_strength": 10}},
    {"model": ModelAdaptive, "args": [bad_priors], "kwargs": {"name": "ModelAdaptive+AntiPriors_obs-8", "observations_strength": 8, "priors_strength": 10}},

    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-0.25", "observations_strength": 0.25, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-0.5", "observations_strength": 0.5, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-1", "observations_strength": 1, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-2", "observations_strength": 2, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-4", "observations_strength": 4, "observations_default": observations_default}},
    {"model": ModelAdaptive, "args": [None], "kwargs": {"name": "ModelAdaptive_obs-8", "observations_strength": 8, "observations_default": observations_default}},

]

# init random generator -- will be reset before running a new model on a new subject
random_state = RandomState(master_seed)

# init output with lists. will be converted before export to dataframe: set_id, subject_id, model_name, run_number, action_taken, observation
# OrderedDict to guarantee output columns in this order
# TODO: try to optimize memory allocation
output = OrderedDict({
    "ID": [],
    "ID_num": [],
    "action": [],
    "model": [],
    "observation": [],
    "run": [],
    "seed": [],
    "set": []
})

# create list of subjects from all the different sets
subjects = []
for st in sets:
    # generating virtual subjects, looking at all combinations of the two traits
    vs_subjects = VirtualSubjects(data_test, [st[0], st[1]], action=action_name, observation=observation_name, random_state=random_state)
    # we should not go forward if virtual subjects lack data
    if not vs_subjects.check():
        print("WARNING: uncharted areas ahead, virtual subjects do no sastisfy requirements for balanced data, model might crash or give erroneous results.")
    for i in range(vs_subjects.nb_subjects):
        subjects.append(vs_subjects[i])
    
# loop per seed, per model, then subject
for s in range(nb_seeds):
    seed = master_seed + s
    for m in models:
        # new model, reset seed
        random_state.seed(seed)
        for subject in subjects:
            # hacking a bit to have variable and parametrizable arguments
            # minimum set of argument for base class
            args = [subject]
            # adding arguments for this specific model
            if "args" in m:
                args = m["args"] + args
            # same for optional arguments
            kwargs = {"random_state":random_state}
            if "kwargs" in m:
                kwargs.update(m["kwargs"])
            # retrieve and launch model
            model_class = m["model"]
            model = model_class(*args, **kwargs)
            print("=== seed %i -- model: %s -- subject ID %i (%s)  ===" % (s, model.getName(), subject.ID, subject.getName()))
    
            for r in range(nb_runs):
                # run model, append result to dataframe
                action, obs = model.tick()
                output["action"].append(action)
                output["observation"].append(obs)
                output["set"].append(subject.getSet())
                output["ID"].append(subject.getName())
                output["ID_num"].append(subject.ID)
                output["model"].append(model.getName())
                output["run"].append(r)
                output["seed"].append(seed)

           
# exporting data
df = pd.DataFrame(output)
print("Exporting to: " + output_file)
df.to_csv(output_file, index=False, compression="bz2")
