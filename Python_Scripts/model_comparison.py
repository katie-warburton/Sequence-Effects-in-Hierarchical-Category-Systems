import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from Python_Scripts import OrderedCategorySystem as OCS
from Python_Scripts import RationalCategorySystem as RCS

def get_folds(participants, k=5, seed=18):
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    return kf.split(participants)

def split_test(data):
    two = [d for d in data if d[0] == 2]
    three = [d for d in data if d[0] == 3]
    return (two, three)

def ocs_cross_val(train, test, alphas, temps, best_params, verbose):
    best_a_greedy, _ = OCS.find_best_params(train, alphas[1:], determ=True)
    greedy_ll_2, greedy_ll_3 = OCS.get_test_log_likes(test, determ=True, alpha=best_a_greedy)
    best_params[0]['alpha'].append(best_a_greedy)
    best_t_soft, best_a_soft, _ = OCS.find_best_params(train, (temps, alphas))
    soft_ll_2, soft_ll_3 = OCS.get_test_log_likes(test, temp=best_t_soft, alpha=best_a_soft)
    best_params[1]['alpha'].append(best_a_soft)
    best_params[1]['T'].append(best_t_soft)
    best_t_noNoise, _, _ = OCS.find_best_params(train, (temps, alphas[:1]))
    noNoise_ll_2, noNoise_ll_3 = OCS.get_test_log_likes(test, temp=best_t_noNoise, alpha=0.0)
    best_params[2]['T'].append(best_t_noNoise)
    if verbose:
        print(f'Two-level CKMM:\n\tGreedy loglike = {round(greedy_ll_2,1)},  α = {round(best_a_greedy,2)}\n\tSoftmax loglike = {round(soft_ll_2,1)}, τ = {round(best_t_soft,2)}, α = {round(best_a_soft,2)}\n\tNo Noise loglike = {round(noNoise_ll_2, 2)}, τ = {round(best_t_noNoise,2)}')
        print(f'Three-level CKMM:\n\tGreedy loglike = {round(greedy_ll_3,1)},  α = {round(best_a_greedy,2)}\n\tSoftmax loglike = {round(soft_ll_3,1)}, τ = {round(best_t_soft,2)}, α = {round(best_a_soft,2)}\n\tNo Noise loglike = {round(noNoise_ll_3, 2)}, τ = {round(best_t_noNoise,2)}')
    return greedy_ll_2, greedy_ll_3, soft_ll_2, soft_ll_3, noNoise_ll_2, noNoise_ll_3

def rcs_cross_val(train, test, alphas, clustering_constraints, depth, item_space, best_params, verbose):
    best_c_map, best_a_map, _ = RCS.find_best_params(train, item_space, depth, (clustering_constraints, alphas[1:]), determ=True)
    map_ll, _ = RCS.get_loglike_and_n(test, item_space, depth, c=best_c_map, alpha=best_a_map, determ=True)
    best_params[depth][0]['alpha'].append(round(best_a_map,2))
    best_params[depth][0]['c'].append(round(best_c_map,2))
    best_c_particle, best_a_particle, _ = RCS.find_best_params(train, item_space, depth, (clustering_constraints, alphas))
    particle_ll, _ = RCS.get_loglike_and_n(test, item_space, depth, c=best_c_particle, alpha=best_a_particle)
    best_params[depth][1]['alpha'].append(round(best_a_particle, 2))
    best_params[depth][1]['c'].append(round(best_c_particle, 2))
    if verbose:
        if depth == 2:
            depth_str = 'Two'
        else:
            depth_str = 'Three'
        print(f'{depth_str}-level rcm:\n\tMAP loglike = {round(map_ll, 1)}, α = {round(best_a_map,2)}, c = {round(best_c_map,2)}')
        print(f'\tParticle loglike = {round(particle_ll,1)}, α = {round(best_a_particle,2)}, c = {round(best_c_particle,2)}')
    return map_ll, particle_ll

def cross_validation(ocs_data, rcm_data, item_space, participants, k, temps, alphas, clustering_constraints, verbose=False):
    folds = get_folds(participants, k=11)
    two_lls, three_lls = np.zeros(shape=(k, 5)), np.zeros(shape=(k, 5)),
    best_params_ocs = [{'alpha': []}, {'alpha': [], 'T': []}, {'T': []}]
    best_params_rcm = {2: [{'alpha': [], 'c': []}, {'alpha': [], 'c': []}], 3:[{'alpha': [], 'c': []}, {'alpha': [], 'c': []}]}
    i = 0
    rcm2, rcm3 = rcm_data
    for train_idx, test_idx in folds:
        print(f'Fold {i+1}')
        train = {participants[idx]: ocs_data[participants[idx]] for idx in train_idx}
        test= {participants[idx]: split_test(ocs_data[participants[idx]]) for idx in test_idx}
        greedy_ll_2, greedy_ll_3, soft_ll_2, soft_ll_3, noNoise_ll_2, noNoise_ll_3 = ocs_cross_val(train, test, alphas, temps, best_params_ocs, verbose)
        # rand_2, rand_3 = OCS.get_test_log_likes(test, alpha=1.0)
        # print(rand_2, rand_3)
        train2 = {participants[idx]: rcm2[participants[idx]] for idx in train_idx}
        test2 = {participants[idx]: rcm2[participants[idx]] for idx in test_idx}
        train3 = {participants[idx]: rcm3[participants[idx]] for idx in train_idx}
        test3 = {participants[idx]: rcm3[participants[idx]] for idx in test_idx}
        map_ll_2, particle_ll_2 = rcs_cross_val(train2, test2, alphas, clustering_constraints, 2, item_space, best_params_rcm, verbose)
        map_ll_3, particle_ll_3 = rcs_cross_val(train3, test3, alphas, clustering_constraints, 3, item_space, best_params_rcm, verbose)
        two_lls[i,:] = [greedy_ll_2, soft_ll_2, noNoise_ll_2, map_ll_2, particle_ll_2]
        three_lls[i,:] = [greedy_ll_3, soft_ll_3, noNoise_ll_3, map_ll_3, particle_ll_3] 
        i += 1
    return two_lls, three_lls, best_params_ocs, best_params_rcm

def format_crossval_data(two_lls, three_lls):
    two_df = pd.DataFrame(two_lls, columns=['Greedy', 'SoftMax\n(full)', 'SoftMax\n(α = 0)', 'MAP', 'Particle'])
    two_df['DEPTH'] = 'Two'
    two_df['FOLD'] = [i for i in range(1, 12)]
    two_df['RANDOM'] = np.log((1/3))*(30*13)
    three_df = pd.DataFrame(three_lls, columns=['Greedy', 'SoftMax\n(full)', 'SoftMax\n(α = 0)', 'MAP', 'Particle'])
    three_df['DEPTH'] = 'Three'
    three_df['FOLD'] = [i for i in range(1, 12)]
    three_df['RANDOM'] = np.log((1/7))*(30*13)
    cross_val_df = pd.concat([two_df, three_df])
    long_cross_val = cross_val_df.melt(id_vars=['DEPTH', 'FOLD' ,'RANDOM'], var_name = 'MODEL', value_name='LOGLIKE')
    long_cross_val['TYPE'] = np.where(((long_cross_val.MODEL == 'Greedy') | (long_cross_val.MODEL == 'SoftMax\n(full)') | (long_cross_val.MODEL == 'SoftMax\n(α = 0)')), 'CKMM', 'RMC')
    long_cross_val['GAIN'] = long_cross_val['LOGLIKE'] - long_cross_val['RANDOM'] 
    return long_cross_val
