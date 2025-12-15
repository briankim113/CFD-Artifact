import numpy as np
import copy

class Exact_Solver:
    def __init__(self, lin_reg, data_obj, target, args):
        self.lin_reg = lin_reg
        self.data_obj = data_obj
        self.label_perturb = args.label_per
        self.robust_radius = args.robust_rad
        self.target = target
        self.demo_phi = args.demo_phi
        self.demo_phi_val = args.demo_phi_val
        if args.max_label_flips == None:
            self.max_label_flips = 0.25 * self.lin_reg.x_train.shape[0]
        else:
            self.max_label_flips = args.max_label_flips

    def block_out_targeted_indices(self, matr_prod_x_abs):
        ''' If limiting Delta (i.e., label flipping) to only some points, make it so
            ineligible labels will not be flipped
        '''
        if self.target.target_val == -1:
            invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] == 0)[1]
            matr_prod_x_abs[0,invalid_indices] = -1

            if self.target.target_dir == 1:
                # can only change labels that have neg_class.
                invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] == 1)[1]
                # filter invalid indices to only include those with self.lin_reg.y_train == self.neg_class
                invalid_indices = invalid_indices[np.where(self.lin_reg.y_train[invalid_indices] == self.data_obj.neg_class)[0]]
                matr_prod_x_abs[0,invalid_indices] = -1
            elif self.target.target_dir == -1:
                # can only change labels that have neg_class.
                invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] == 1)[1]
                invalid_indices = invalid_indices[np.where(self.lin_reg.y_train[invalid_indices] == 1)[0]]
                matr_prod_x_abs[0,invalid_indices] = -1
        else:
            invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] != self.target.target_val)[1]
            matr_prod_x_abs[0,invalid_indices] = -1
            if self.target.target_dir == 1:
                # can only change labels that have neg_class.
                invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] == self.target.target_val)[1]
                # filter invalid indices to only include those with self.lin_reg.y_train == self.neg_class
                invalid_indices = invalid_indices[np.where(self.lin_reg.y_train[invalid_indices] == 1)[0]]
                matr_prod_x_abs[0,invalid_indices] = -1
            elif self.target.target_dir == -1:
                # can only change labels to neg_class
                invalid_indices = np.where(np.transpose(self.lin_reg.x_train)[self.target.target_index] == self.target.target_val)[1]
                invalid_indices = invalid_indices[np.where(self.lin_reg.y_train[invalid_indices] == self.data_obj.neg_class)[0]]
                matr_prod_x_abs[0,invalid_indices] = -1
        return matr_prod_x_abs

    def find_perturbation_regression(self, x):
        orig_label = np.matmul(np.transpose(np.matmul(self.lin_reg.matr_prod, np.transpose(self.lin_reg.y_train))), np.transpose(x))[0,0]    
        matr_prod_x = np.matmul(x, self.lin_reg.matr_prod)
        matr_prod_x_abs = np.absolute(copy.deepcopy(matr_prod_x))

        if self.target.target_index is not None:
            matr_prod_x_abs = self.block_out_targeted_indices(matr_prod_x_abs)

        used_indices = []

        same = True
        iter = 0

        goal_label_max = orig_label + self.robust_radius
        goal_label_min = orig_label - self.robust_radius
        cur_label_min, cur_label_max = orig_label, orig_label

        while same == True and iter < self.max_label_flips:
            iter += 1 
            max_index = np.where(matr_prod_x_abs == (np.amax(matr_prod_x_abs)))[1][0]
            if matr_prod_x_abs[0,max_index] == -1:
                continue # edge case, flipped all labels
            
            matr_prod_x_abs[0,max_index] = -1
            used_indices.append(max_index)

            if matr_prod_x[0, max_index] > 0:
                self.y_mod_min[0,max_index] -= self.label_perturb
                self.y_mod_max[0,max_index] += self.label_perturb
                cur_label_min -= self.label_perturb * matr_prod_x[0,max_index]
                cur_label_max += self.label_perturb * matr_prod_x[0,max_index]
            else:
                self.y_mod_min[0,max_index] += self.label_perturb
                self.y_mod_max[0,max_index] -= self.label_perturb
                cur_label_min += self.label_perturb * matr_prod_x[0,max_index]
                cur_label_max -= self.label_perturb * matr_prod_x[0,max_index]
            
            if cur_label_min <= goal_label_min:
                same = False 
                self.success = True
                # double check our work
                if not np.matmul(np.transpose(np.matmul(self.lin_reg.matr_prod,np.transpose(self.y_mod_min))), np.transpose(x))[0,0] <= goal_label_min:
                    print("ERROR: actual val not satisfied (min)")
            elif cur_label_max >= goal_label_max:
                same = False
                self.success = True
                # sanity check
                if not np.matmul(np.transpose(np.matmul(self.lin_reg.matr_prod,np.transpose(self.y_mod_max))), np.transpose(x))[0,0] >= goal_label_max:
                    print("ERROR: actual val not satisfied (max)")
        self.perturbation_indices = used_indices
        if self.success:
            self.perturbation_size = len(used_indices)
        else:
            self.perturbation_size = -1
        
    def find_perturbation_cat(self, x, k_indices):
        neg_class = self.data_obj.neg_class
        if neg_class == 0:  # added: {0,1} means <0.5 is 0 and >0.5 is 1
            threshold, multiplier = 0.5, 1
        else:               # added: {-1,1} means <0 is -1 and >0 is 1
            threshold, multiplier = 0, 2

        # added: calculate the resulting \hat{y} and see what is our orig_label (oracle)
        # added: then the negation of it will be the goal label
        # added: no need to call the "model" b/c the matmul equation considers the theta derivation
        
        # added: changed this equation to be more like Eq in 3.3
        self.theta = np.matmul(self.lin_reg.matr_prod, self.lin_reg.y_train)
        orig_val = np.matmul(x, self.theta)[0,0]
        
        if orig_val > threshold: 
            orig_label = 1
            goal_label = neg_class
        else:
            orig_label = neg_class 
            goal_label = 1

        # added: note that the predicted val is not necessarily restricted to [0,1], b/c best linear fit doesn't respect non-negative
        # print("y_hat LR:", orig_val, "y_hat_label LR:", orig_label)
        self.y_hat_label = orig_label
        
        # added: initialization
        cur_prob = orig_val
        matr_prod_x = np.matmul(x, self.lin_reg.matr_prod)          # added: matr_prod_x is "z" in Eq. 4, row vector
        matr_prod_x_abs = np.absolute(copy.deepcopy(matr_prod_x))
        if self.target.target_index is not None:
            matr_prod_x_abs = self.block_out_targeted_indices(matr_prod_x_abs)
        self.matr_prod_x_abs = copy.deepcopy(matr_prod_x_abs)
        
        # added
        k_to_orig_idx_dict = {k_index: orig_index for k_index, orig_index in zip(range(len(k_indices)), k_indices)}
        # print("k_to_orig_idx_dict", k_to_orig_idx_dict)
        
        indexed_arr = list(enumerate(np.ravel(matr_prod_x_abs)))
        indexed_arr_mapped = [(k_to_orig_idx_dict[index], value) for index, value in indexed_arr]
        sorted_arr_mapped = sorted(indexed_arr_mapped, key=lambda x: x[1], reverse=True) # x[0] is index, x[1] is the value in original arr
        # print("sorted_arr_mapped", sorted_arr_mapped)
        
        # y_train_indices sorted by impact on x_test, from largest to smallest
        self.sorted_y_train_indices = [index for index, _ in sorted_arr_mapped]

        # added: main loop, but we really need if LR succeeds or not
        # added: just using self.y_mod_min because for binary cat, there is only one direction you can go, either pos to neg or neg to pos
        # added: does not necessarily mean that we are forcing only one direction
        same=True
        used_indices = []
        iter = 0
        while same == True and iter < self.max_label_flips: # added: set budget to max_label_flips, just like regression
            iter+=1
            max_index = np.where(matr_prod_x_abs == (np.amax(matr_prod_x_abs)))[1][0] # added: max_index = index of the maximum z value, the order doesn't change b/c z is fixed on X and x which doesn't change
            # print(max_index, matr_prod_x[0,max_index])

            if matr_prod_x_abs[0,max_index] == -1:  # added: [0,max_index] because z is a row vector
                continue # edge case, flipped all labels            
            matr_prod_x_abs[0,max_index] = -1   # added: to track which ones we have flipped


            # added: enough to consider y_mod_min in the case of categorical (unlike regression which also includes y_mod_max) 
            if orig_label - goal_label > 0: # orig label 1, goal -1: want to decrease
                if matr_prod_x[0,max_index] > 0 and self.lin_reg.y_train[max_index,0] == 1: # added: z is positive and y_train is positive
                    self.y_mod_min[max_index,0] = neg_class 
                    cur_prob -= multiplier * matr_prod_x[0,max_index] 
                    used_indices.append(max_index) 
                elif matr_prod_x[0,max_index] < 0 and self.lin_reg.y_train[max_index,0] == neg_class: # added: z is negative and y_train is negative
                    self.y_mod_min[max_index,0] = 1
                    cur_prob += multiplier * matr_prod_x[0,max_index] 
                    used_indices.append(max_index)

            else: # orig label -1, goal 1: want to increase
                if matr_prod_x[0,max_index] > 0 and self.lin_reg.y_train[max_index,0] == neg_class: # added: z is positive and y_train is negative
                    self.y_mod_min[max_index,0] = 1
                    cur_prob += multiplier * matr_prod_x[0,max_index] 
                    used_indices.append(max_index)
                elif matr_prod_x[0,max_index] < 0 and self.lin_reg.y_train[max_index,0] == 1: # added: z is negative and y_train is positive
                    self.y_mod_min[max_index,0] = neg_class 
                    cur_prob -= multiplier * matr_prod_x[0,max_index]
                    used_indices.append(max_index)


            # added: managed to flip label from -1 to 1
            if goal_label == 1 and cur_prob > threshold: 
                same = False
                self.success = True
                # sanity check 
                if not np.matmul(np.transpose(np.matmul(self.lin_reg.matr_prod, self.y_mod_min)), np.transpose(x))[0,0] >= threshold:
                    print("ERROR: actual val not satisfied (trying to maximize label)")
            
            # added: managed to flip label from 1 to -1
            elif goal_label == neg_class and cur_prob < threshold: 
                same = False
                self.success = True
                # sanity check 
                if not np.matmul(np.transpose(np.matmul(self.lin_reg.matr_prod, self.y_mod_min)), np.transpose(x))[0,0] <= threshold:
                    print("ERROR: actual val not satisfied (trying to minimize label)")

        # added: succeeded in achieving the goal label OR ran out of budget (currently set to the entire label set)
        self.perturbation_indices = used_indices
        if self.success:
            self.perturbation_size = len(used_indices)
            # added: added
            # print("test prob [orig,mod]", [orig_val, cur_prob]) # cur_label evaluated along threshold
        else:
            self.perturbation_size = -1


    # added: THIS TRIGGERS THE MAIN FUNCTION IN ALGORITHM 1    
    def find_perturbation(self, start_index, k_indices, ignore_indices = None):
        self.success = False
        # print("index:", start_index)

        x = self.lin_reg.x_test[start_index]    # added: this is the x_test instance at this iteration
        # print("x_test:", np.ravel(x))           # added: last "1" is for considering bias in calculation

        y = self.lin_reg.y_test[start_index]    # added: added this, so we can compare true label vs. prediction
        # print("y_test:", np.ravel(y)[0])        # added: income_test0.csv instance 109 (line 111), true label is 0, predicted label is 1, so label flipping is done for 1 to 0

        if ignore_indices is not None:
            # TO DO remove these entries of x
            pass
        assert(self.lin_reg.matr_prod.shape[1] == self.lin_reg.y_train.shape[0])
        assert(self.lin_reg.matr_prod.shape[0] == x.shape[1])

        # added: return "not valid"
        if self.demo_phi is not None:
            if float(self.demo_phi_val) == -1:
                if x[0,self.demo_phi] == 0:
                    return 0
            elif x[0,self.demo_phi] != float(self.demo_phi_val):
                return 0
       
        self.y_mod_min = copy.deepcopy(self.lin_reg.y_train)
        self.y_mod_max = copy.deepcopy(self.lin_reg.y_train)

        if self.data_obj.regression:
            self.find_perturbation_regression(x)
        else:
            self.find_perturbation_cat(x, k_indices)
        return 1


