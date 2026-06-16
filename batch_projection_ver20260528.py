#%%
#import library
import numpy as np
import scipy as sp
import scipy as sp
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import os
import csv
from datetime import datetime
import time
import math
import sys

#information or service goods price
p0 = np.float64(10)
#beta = agglomeration parameter
beta = np.float64(1)
#L_f = amount of lobour force(based on Fujita and Ogawa)
L_F = np.float64(10)
#epsilon = negative externality
epsilon = np.float64(sys.argv[1])
#c = production elascity of transport level goods
c = np.float64(0.2)
#sF = Input amount of land used by firms(based on Fujita and Ogawa)
sF = np.float64(1)
#sH = Input amount of land used by household(based on Fujita aand Ogawa)
sH = np.float64(0.1)
#A_bar = production_function_constraint
A_bar = np.float64(0.6)*np.log(sF)+np.float64(0.2)*np.log(L_F)
#gamma = land developping parameter
gamma = np.float64(0.15)
#model configurations
#self distance
self_distance = np.float64(0.5)
#mesh_size
mesh_size = 9

#optimal projection dynamic algorythm parameter
delta_bar = 10.0
psi = 0.9
theta = math.pi/4
theta_reset = math.pi/16
m0 = 0

#tolerance
tol = 1e-5


#create n×n size mesh grid
def create_mesh_and_index(mesh_size):
    """
    n: grid size(square lattice）
    value of return:
      X, Y: cordination matirix for each points(shape=(n,n))
      index_grid: continuous number matrix of each points (0..n^2-1)  (shape=(n,n))
      index mapping as  row-major (i*n + j)
    """
    #create array of x = [0,1,...,n-1] 
    x = np.arange(mesh_size, dtype=np.int32)
    #convert to mesh grid (where  X[i,j]=i, Y[i,j]=j )
    X, Y = np.meshgrid(x, x, indexing='ij')
    #create coutinuous index matrix of each points
    index_grid = np.arange(mesh_size * mesh_size).reshape(mesh_size,mesh_size)

    return X, Y, index_grid

#define original household distribution file(Axis=0(Array):i Axix=1(Row):j)
def read_household_distribution(household_csv_path):
    df_household_distribution = pd.read_csv(household_csv_path,header = None)
    #df_household_distribution_edited = df_household_distribution.iloc[0:81,1:82]
    original_household_distribution = np.array(df_household_distribution)

    return original_household_distribution

#create household distribution vector(axis =0:living)
def create_household_distribution(household_distribution):
    household_distribution_vector = np.sum(household_distribution,axis = 0)

    return household_distribution_vector

#create businessfirm distribution matrix(axis = 1:row)
def create_businessfirm_distribution(household_distribution,L_F):
    businessfirm_distribution_vector = np.sum(household_distribution,axis = 1)/L_F

    return businessfirm_distribution_vector

#correspond index to coordinates,household distribution, and businessfirm distribution
def make_flat_table(index_grid, X, Y, household_distribution_vector, businessfirm_distribution_vector):
    flat_matrix = np.zeros(index_grid.size, dtype=[("index",np.int32),("x",np.float64),("y",np.float64),("household",object),("business",object),])

    flat_matrix["index"] = index_grid.ravel()
    flat_matrix["x"] = X.ravel()
    flat_matrix["y"] = Y.ravel()
    flat_matrix["household"] = household_distribution_vector
    flat_matrix["business"] = businessfirm_distribution_vector 

    return flat_matrix

#calculate distance from j to k(j:row,k:array)
def calculate_distance_matrix(flat_matrix):
    index_vector = flat_matrix["index"]
    j_x = flat_matrix["x"][index_vector][:,None]
    j_y = flat_matrix["y"][index_vector][:,None]
    k_x = flat_matrix["x"][index_vector][None,:]
    k_y = flat_matrix["y"][index_vector][None,:]

    d_jk_matrix = np.hypot(j_x-k_x,j_y-k_y)
    np.fill_diagonal(d_jk_matrix,self_distance)

    return d_jk_matrix

#calculate aggeregated  distance decay vector at j
def calculate_aggregate_decaid_aggromeration_effect_at_j(d_jk_matrix,businessfirm_distribution_vector,tau):
    distance_decaied_matrix = np.exp(-tau * d_jk_matrix)
    distance_decaied_agglomeration_effect_matrix = distance_decaied_matrix*businessfirm_distribution_vector
    sum_F_vector = distance_decaied_agglomeration_effect_matrix.sum(axis=1,keepdims = False)

    return sum_F_vector

#calculate land rents at j
def calculate_land_rent(flat_matrix,household_distribution_vector,businessfirm_distribution_vector,gamma,sH,sF):
    index_vector = flat_matrix["index"]
    N_j = household_distribution_vector[index_vector]
    M_j = businessfirm_distribution_vector[index_vector]
    r_vector= 2*gamma*(sH*N_j+sF*M_j)

    return r_vector

# define firm exist vector
def create_firm_exist_vector(businessfirm_distribution_vector):
    # まず 0 でない企業を 1、それ以外を 0 に
    firm_exist_vector_boolean = businessfirm_distribution_vector > 0
    firm_exist_vector = firm_exist_vector_boolean.astype(np.float64)
    
    # 0 の要素を 1e-6 に置き換え
    firm_exist_vector[firm_exist_vector == 0] = 1e-6

    return firm_exist_vector

#assets at j and k
def assets_stride(household_distribution,L_F):
    n_jk = household_distribution.astype(np.float64)
    n_jk = np.clip(n_jk,1e-6,None)

    business_distribution = np.sum(household_distribution,axis = 1)/L_F

    business_at_j = business_distribution[:,None]
    business_at_k = business_distribution[None,:]
    businessfirm_amount_product = (business_at_j * business_at_k)
    np.fill_diagonal(businessfirm_amount_product,business_distribution)
    m_jk = businessfirm_amount_product-np.ones_like(businessfirm_amount_product)
    m_jk = np.clip(m_jk,1e-6,None)

    return n_jk,m_jk

#define implicit wage equation
def implicit_wage_equation_use_wage(wage,mesh_size,p0,A_bar,beta,sum_F_vector,L_F,r_vector,c,epsilon,d_jk_matrix,sH,sF,x,n_jk,m_jk,firm_exist_vector):
    #define amount of businessfirm point
    business_firm_point_count = (mesh_size)**2

    #create and initialise residual
    residual = np.zeros(business_firm_point_count)

    eq1_first_term = (p0*A_bar*beta*sum_F_vector)/L_F
    eq1_second_term = -1*(sF*r_vector)/L_F
    eq1_third_term = -1*(p0*c*beta*sum_F_vector)/L_F

    eq1 = eq1_first_term + eq1_second_term + eq1_third_term

    eq2_coefficient = (c*beta*sum_F_vector)/L_F

    eq2_numerator = p0*c*beta*sum_F_vector

    eq2_denominator_inside_coefficient = 2*epsilon*d_jk_matrix

    eq2_denominator_inside_first_term_common = (1-x)*(wage-sH*r_vector)
    eq2_denominator_inside_first_term = n_jk*eq2_denominator_inside_first_term_common[:,None]

    eq2_denominator_inside_second_term_common = c*beta*sum_F_vector
    eq2_denominator_inside_second_term = m_jk*eq2_denominator_inside_second_term_common[:,None]

    eq2_denominator = 1/np.sqrt(eq2_denominator_inside_coefficient*(eq2_denominator_inside_first_term + eq2_denominator_inside_second_term))

    eq2_fraction = eq2_numerator*eq2_denominator

    eq2 = eq2_coefficient*np.log(np.sum(eq2_fraction,axis = 1))

    wage_at_j_full = eq1 + eq2
    wage_at_j = wage_at_j_full*firm_exist_vector

    wage = wage * firm_exist_vector

    residual = np.subtract(wage,wage_at_j)

    return residual

#solve implicit wage equation
def solve_implicit_wage_equation(w0,sum_F_vector,r_vector,n_jk,m_jk,d_jk_matrix,mesh_size,firm_exist_vector):
    w0 = w0*firm_exist_vector
    solved_wage =sp.optimize.root(lambda wage:implicit_wage_equation_use_wage(wage,mesh_size,p0,A_bar,beta,sum_F_vector,L_F,r_vector,c,epsilon,d_jk_matrix,sH,sF,x,n_jk,m_jk,firm_exist_vector),w0,method = "hybr").x

    return solved_wage

#calculate transport service price
def transport_service_price(epsilon,d_jk_matrix,n_jk,m_jk,x,p0,wage,sH,r_vector,c,beta,sum_F_vector):
    inside_coefficient = 2*epsilon*d_jk_matrix
    inside_first_term = n_jk*(1-x)*(wage-sH*r_vector)
    inside_second_term = m_jk*(c*beta*p0*sum_F_vector)
    inside = inside_coefficient*(inside_first_term + inside_second_term)

    p_jk_matrix = np.sqrt(inside)
    return p_jk_matrix

#define transport goods demand by businessfirm at j
def businessfirm_transport_goods_demand(p0,c,beta,sum_F_vector,p_jk_matrix):
    #define numerator
    numerator = p0*c*beta*sum_F_vector

    #calculate inside deliminator
    deliminator = p_jk_matrix

    #calculate alpha_jk_F
    alpha_jk_F_matrix = numerator/deliminator

    return alpha_jk_F_matrix

#define indirect utility
def indirect_utility_function_stride_ij(wage,sH,r_vector,x,p_jk_matrix):
    eq1_base = x*(wage-sH*r_vector)
    eq1_base = np.clip(eq1_base,0,None)
    eq1 = np.pow(eq1_base,x)

    eq2_base = ((1-x)*(wage-sH*r_vector))/p_jk_matrix
    eq2_base= np.clip(eq2_base,0,None)
    eq2 = np.pow(eq2_base,(1-x))

    indirect_utility_matrix = eq1*eq2
    if indirect_utility_matrix.min()<0:
        print(eq1_base,eq2_base)

    return indirect_utility_matrix

#define projection dynamics
def projection_dynamics(indirect_utility_matrix,household_distribution):
    total_population = np.sum(household_distribution)

    h_vector = household_distribution.T.ravel()
    v_vector = indirect_utility_matrix.T.ravel()
    v_proj = v_vector - np.sum(v_vector)/(mesh_size**4) + h_vector
    np_proj = np.count_nonzero(v_proj)

    while np.min(v_proj) < 0:
        v_proj[v_proj < 0] = 0
        p_proj = np.sign(v_proj)
        np_proj = np.count_nonzero(v_proj)
        delta_proj = -np.sum(v_proj)/np_proj + total_population/np_proj
        v_proj += delta_proj*p_proj

    F_vector = v_proj - h_vector

    projection_norm = np.linalg.norm(F_vector)
    projection_matrix = F_vector.reshape([mesh_size**2,mesh_size**2]).T

    return projection_matrix,projection_norm 

#calculate window size
def calculate_window_size(iteration_count):
    if iteration_count < 1000:
        window_size = iteration_count
    else: 
        window_size = int(0.1*iteration_count)

    return window_size
 
#calculate average difference last 10%
def avg_diff_last_10_percent(history,window_size):
    #get recent 10% data
    recent_data = np.array(history[-window_size:])

    if len(recent_data) <2 :
        return np.inf

    #calculate differences
    diffs = np.diff(recent_data)

    return np.mean(np.abs(diffs))


#calculate gradient of last 10%
def calculate_gradient_last_10_percent(history, window_size):
    recent = np.array(history[-window_size:])
    if len(recent) < 2:
        return 0.0

    x = np.arange(len(recent))
    
    return np.polyfit(x, recent, 1)[0]

#solve
def longrun_equilibrium(w0,initial_household_distribution,mesh_size,c,x,beta,gamma,tau,epsilon,sH,sF,L_F,tol,projection_norm_csv_dir,delta_bar,psi,theta,theta_reset,m0):
    iteration_count = 0
    max_iter = 500000
    max_history = int(max_iter*0.1)
    condition = "initial"
    x_str = f"{x:3f}"
    tau_str = f"{tau:.3f}"
    file_name = f"projection_norm_epsilon={epsilon}_x={x_str}_tau={tau_str}.csv"
    norm_path = os.path.join(projection_norm_csv_dir,file_name)
    
    with open(norm_path,"w",newline = "",encoding = "utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration","projection_norm"])

        origin_destination = initial_household_distribution.astype(np.float64).copy()
        X, Y, index_grid = create_mesh_and_index(mesh_size)
        household_distribution_vector = create_household_distribution(origin_destination)
        businessfirm_distribution_vector = create_businessfirm_distribution(origin_destination,L_F)
        flat_matrix = make_flat_table(index_grid, X, Y, household_distribution_vector, businessfirm_distribution_vector)
        total_population = (flat_matrix["household"].astype(np.float64)).sum()
        d_jk_matrix = calculate_distance_matrix(flat_matrix)

        sum_F_vector = calculate_aggregate_decaid_aggromeration_effect_at_j(d_jk_matrix,businessfirm_distribution_vector,tau)
        r_vector = calculate_land_rent(flat_matrix,household_distribution_vector,businessfirm_distribution_vector,gamma,sH,sF)
        firm_exist_vector = create_firm_exist_vector(businessfirm_distribution_vector)
        n_jk,m_jk = assets_stride(origin_destination,L_F)
        wage = solve_implicit_wage_equation(w0,sum_F_vector,r_vector,n_jk,m_jk,d_jk_matrix,mesh_size,firm_exist_vector)
        p_jk_matrix = transport_service_price(epsilon,d_jk_matrix,n_jk,m_jk,x,p0,wage,sH,r_vector,c,beta,sum_F_vector)
        indirect_utility_matrix = indirect_utility_function_stride_ij(wage,sH,r_vector,x,p_jk_matrix)

        projection_norm = float("inf")
        decrease_history = []

        print("Initial total population:", total_population)

        m = m0
        while True:
            projection_matrix, projection_norm = projection_dynamics(indirect_utility_matrix, origin_destination)
            iteration_count += 1
            is_decrease = False

            decrease_history.append(projection_norm)
            if len(decrease_history) > max_history:
                decrease_history.pop(0)
            
            window_size = calculate_window_size(iteration_count)
            mean_change = avg_diff_last_10_percent(decrease_history,window_size)

            if len(decrease_history)<2:
                revise_rate = delta_bar*(psi**m)
                origin_destination += projection_matrix*revise_rate

                writer.writerow([iteration_count,projection_norm])

                continue

            #convergence checking
            #strictly convergence
            if projection_norm <= tol:
                condition = "strictly_convergence"
                print("Converged by tolerance")

                writer.writerow([iteration_count,projection_norm])

                break

            #max iteration constraint
            elif iteration_count >= max_iter:
                #get recent 10% data
                recent_data = np.array(decrease_history[-window_size:])

                #get amplitude in order to consider stagnation or oscillation
                amplitude = np.abs(max(recent_data) - min(recent_data))

                #check changing sine
                diffs = np.diff(recent_data)
                sign_changes = np.sum(np.diff(np.sign(diffs)) !=0)

                #calculate slope
                slope = calculate_gradient_last_10_percent(decrease_history,window_size)

                #check oscillation or not
                if (mean_change < tol) and (amplitude > tol) and (sign_changes >= 0.01*max_iter):
                    condition = "oscillation"
                    print("we define the condition as a oscillation and abort calculation")

                    writer.writerow([iteration_count,projection_norm])

                    break

                #check estimated convergence or not
                elif (mean_change < tol) and (slope < -tol):
                    condition = "estimated_convergence"
                    print("we estimate as a convergence and abort calculation")

                    writer.writerow([iteration_count,projection_norm])

                    break

                #check stagnation or not
                elif (mean_change < tol) and (np.abs(slope) <= tol):
                    condition = "stagnation"
                    print("we define the condition as a stagnation and abort calculation")

                    writer.writerow([iteration_count,projection_norm])

                    break

                else:
                    condition = "not_convergence"
                    print("we define the condition as a not-convergence and abort calculation")

                    writer.writerow([iteration_count,projection_norm])

                    break

            #continue calculation
            else:
                m_iter = 0
                while True:
                    origin_destination_m = origin_destination + delta_bar*(psi**m)*projection_matrix
                    household_m = create_household_distribution(origin_destination_m)
                    businessfirm_m = create_businessfirm_distribution(origin_destination_m, L_F)
                    flat_matrix_m = make_flat_table(index_grid, X, Y, household_m, businessfirm_m)
                    total_population_m = (flat_matrix["household"].astype(np.float64)).sum()
                    d_jk_matrix_m = calculate_distance_matrix(flat_matrix_m)

                    sum_F_vector_m = calculate_aggregate_decaid_aggromeration_effect_at_j(d_jk_matrix_m, businessfirm_m, tau)
                    r_vector_m = calculate_land_rent(flat_matrix_m, household_m, businessfirm_m, gamma, sH, sF)
                    firm_exist_vector_m = create_firm_exist_vector(businessfirm_m)
                    n_jk_m, m_jk_m = assets_stride(origin_destination_m, L_F)
                    wage_m = solve_implicit_wage_equation(w0, sum_F_vector_m, r_vector_m, n_jk_m, m_jk_m, d_jk_matrix_m, mesh_size, firm_exist_vector_m)
                    p_jk_matrix_m = transport_service_price(epsilon, d_jk_matrix_m, n_jk_m, m_jk_m, x, p0, wage_m, sH, r_vector_m, c, beta, sum_F_vector_m)
                    indirect_utility_matrix_m = indirect_utility_function_stride_ij(wage_m, sH, r_vector_m, x, p_jk_matrix_m)

                    projection_matrix_m, projection_norm_m = projection_dynamics(indirect_utility_matrix_m, origin_destination_m)
                    dot = np.dot(projection_matrix.ravel(), projection_matrix_m.ravel()) / np.linalg.norm(projection_matrix) / np.linalg.norm(projection_matrix_m)
                    m_iter += 1
                    if dot - math.cos(theta) > 0:
                    
                        break
                    m += 1
            
                # check convergence
                revise_rate = delta_bar*(psi**m)
                origin_destination += projection_matrix*revise_rate
                # population = np.clip(population,0,None)
                # population *= total_population/population.sum()

                if dot > math.cos(theta_reset):
                    m = max(m-1,0)

                household_distribution_vector = create_household_distribution(origin_destination)
                businessfirm_distribution_vector = create_businessfirm_distribution(origin_destination,L_F)
                sum_F_vector = calculate_aggregate_decaid_aggromeration_effect_at_j(d_jk_matrix,businessfirm_distribution_vector,tau)
                r_vector = calculate_land_rent(flat_matrix,household_distribution_vector,businessfirm_distribution_vector,gamma,sH,sF)
                firm_exist_vector = create_firm_exist_vector(businessfirm_distribution_vector)
                n_jk,m_jk = assets_stride(origin_destination,L_F)
                wage = solve_implicit_wage_equation(w0,sum_F_vector,r_vector,n_jk,m_jk,d_jk_matrix,mesh_size,firm_exist_vector)
                p_jk_matrix = transport_service_price(epsilon,d_jk_matrix,n_jk,m_jk,x,p0,wage,sH,r_vector,c,beta,sum_F_vector)
                indirect_utility_matrix = indirect_utility_function_stride_ij(wage,sH,r_vector,x,p_jk_matrix)

                if iteration_count % 100 ==0:
                    print("population_sum:",origin_destination.sum())
                    print("projection_norm:", projection_norm, "m:", m)
                    print("current iteration:",iteration_count)
                    #print("wage:",wage)

    # --- equilibrium の保存 ---
    equilibrium_utility = indirect_utility_matrix
    equilibrium_origin_destination = origin_destination
    equilibrium_wage = wage
    equilibrium_land_rents = r_vector
    equilibrium_p_jk = p_jk_matrix
    equilibrium_condition = condition
    equilibrium_iteration = iteration_count

    print("Final Projection Norm:", projection_norm)

    return projection_norm,equilibrium_utility, equilibrium_origin_destination, equilibrium_wage,equilibrium_land_rents, equilibrium_p_jk,equilibrium_condition,equilibrium_iteration

#check equilibrium codition
def equilibrium_status_check(equilibrium_origin_destination,equilibrium_condition,tol,mesh_size,L_F):
    minimum_economic_agents = np.float64(1)

    #check equilibrium condition 
    if equilibrium_condition in ["strictly_convergence","estimated_convergence"]:
        check_polycentric = equilibrium_origin_destination.copy()
        check_household_polycentric = create_household_distribution(check_polycentric).reshape(mesh_size,mesh_size)
        check_businessfirm_polycentric = create_businessfirm_distribution(check_polycentric,L_F).reshape(mesh_size,mesh_size)


        #主体数が1以上の地点に関するブール行列maskの作成
        existing_household = check_household_polycentric >= minimum_economic_agents
        existing_businessfirm = check_businessfirm_polycentric >= minimum_economic_agents

        #surround boundary with 0
        #household
        padded_household = np.pad(check_household_polycentric, pad_width=1, mode="constant", constant_values=0)

        #extract the amount of one's up/down/left/right neibourhood household
        up_household = padded_household[:-2, 1:-1]
        down_household = padded_household[2:, 1:-1]
        left_household = padded_household[1:-1, :-2]
        right_household = padded_household[1:-1, 2:]

        #define the neccesality of subcentre 
        neighbors_zero_household = (up_household < tol) & (down_household < tol) & (left_household < tol) & (right_household < tol)

        #define subcentre configuration
        household_subcentre = existing_household & neighbors_zero_household
        
        #business firm
        padded_businessfirm = np.pad(check_businessfirm_polycentric, pad_width=1, mode="constant", constant_values=0)

        #extract the amount of one's up/down/left/right neibourhood household
        up_businessfirm = padded_businessfirm[:-2, 1:-1]
        down_businessfirm = padded_businessfirm[2:, 1:-1]
        left_businessfirm = padded_businessfirm[1:-1, :-2]
        right_businessfirm = padded_businessfirm[1:-1, 2:]

        #define the neccesality of subcentre 
        neighbors_zero_businessfirm = (up_businessfirm < tol) & (down_businessfirm < tol) & (left_businessfirm < tol) & (right_businessfirm < tol)

        #define subcentre configuration
        businessfirm_subcentre = existing_businessfirm & neighbors_zero_businessfirm
        
        #integrate subcentre and count
        subcentre_mask = household_subcentre | businessfirm_subcentre
        subcentre_count = np.sum(subcentre_mask)
        theoretical_subcentre_max = ((mesh_size * mesh_size + 1) // 2)

        #check urban configuration
        if 0 < subcentre_count <= theoretical_subcentre_max:
            urban_configuration = "polycentric"
        
        else:
            check_incompletely_or_completely = equilibrium_origin_destination.copy()
            np.fill_diagonal(check_incompletely_or_completely, 0)

            if np.any(check_incompletely_or_completely > minimum_economic_agents):
                urban_configuration = "incompletely_mixed"
                subcentre_count = 0

            else:
                urban_configuration = "completely_mixed"
                subcentre_count = 0

    else:
        urban_configuration = equilibrium_condition
        subcentre_count = 0

    return urban_configuration,subcentre_count


#make csv file
def save_csv(equilibrium_data,name,x,tau,epsilon,csv_dir):
    x_str = f"{np.round(x,3):.3f}"
    tau_str = f"{np.round(tau,3):.3f}"
    epsilon_str = f"{np.round(tau,3):.3f}"
    filename = f"x={x_str},tau={tau_str},epsilon={epsilon_str},{name}.csv"
    path = os.path.join(csv_dir,filename)

    if isinstance(equilibrium_data,np.ndarray) and equilibrium_data.ndim>1:
        with open(path,"w",newline = "") as f:
            writer = csv.writer(f)
            for row in equilibrium_data:
                writer.writerow(row)
    else:
        with open(path,"w",newline = "") as f:
            writer = csv.writer(f)
            if isinstance(equilibrium_data,np.ndarray):
                for v in equilibrium_data.flatten():
                    writer.writerow([v])
            else:
                writer.writerow([equilibrium_data])

#create csv for parameter map
def create_csv_for_parameter_map(x,tau,urban_configuration,subcentre_count,epsilon,projection_norm,equilibrium_iteration,parameter_map_dir):
    x_str = f"{np.round(x,3):.3f}"
    tau_str = f"{np.round(tau,3):.3f}"
    epsilon_str = f"{np.round(epsilon,3):.3f}"

    file_name = f"parameter_map_csv_epsilon={epsilon_str}.csv"
    path = os.path.join(parameter_map_dir,file_name)
    file_exists = os.path.isfile(path)

    with open(path,"a",newline = "",encoding = "utf-8") as f:
        writer = csv.writer(f)

        #if the fike not exist, create new file
        if not file_exists:
            writer.writerow(["x","tau","projection_norm","equilibrium_status","subcentre_count","equilibrium_iteration"])

        writer.writerow([x_str,tau_str,projection_norm,urban_configuration,subcentre_count,equilibrium_iteration])

#define roop function
def run_one_case(initial_household_distribution,mesh_size,c,x,beta,gamma,tau,epsilon,sH,sF,L_F,delta_bar,psi,theta,theta_reset,m0,tol,p0,utility_dir,wage_dir,rent_dir,p_jk_dir,population_dir,parameter_map_dir,projection_norm_csv_dir):
    w0 = np.full(mesh_size**2,1000.0)

    projection_norm,equilibrium_utility, equilibrium_origin_destination, equilibrium_wage,equilibrium_land_rents, equilibrium_p_jk,equilibrium_condition,equilibrium_iteration = longrun_equilibrium(w0,initial_household_distribution,mesh_size,c,x,beta,gamma,tau,epsilon,sH,sF,L_F,tol,projection_norm_csv_dir,delta_bar,psi,theta,theta_reset,m0)
    urban_configuration,subcentre_count = equilibrium_status_check(equilibrium_origin_destination,equilibrium_condition,tol,mesh_size,L_F)
    #utility
    save_csv(equilibrium_utility,"utility",x,tau,epsilon,utility_dir)
    #wage
    save_csv(equilibrium_wage,"wage",x,tau,epsilon,wage_dir)
    #land rents
    save_csv(equilibrium_land_rents,"land_rents",x,tau,epsilon,rent_dir)
    #transport costs
    save_csv(equilibrium_p_jk,"transport_cost",x,tau,epsilon,p_jk_dir)
    #equilibrium origin-destination
    save_csv(equilibrium_origin_destination,"origin-destination",x,tau,epsilon,population_dir)
    #csv for parameter map
    create_csv_for_parameter_map(x,tau,urban_configuration,subcentre_count,epsilon,projection_norm,equilibrium_iteration,parameter_map_dir)

    del equilibrium_utility
    del equilibrium_wage
    del equilibrium_land_rents
    del equilibrium_origin_destination
    del equilibrium_p_jk


#create to list of x and tau
#tau_list = [tau1,tau2,tau3,tau4,tau5,tau6,tau7,tau8,tau9,tau10,tau11]
#x_list = [x9,x10]
#x_list = [x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11]

#epsilon_list = [epsilon1,epsilon2,epsilon3,epsilon4,epsilon5,epsilon6,epsilon7,epsilon8,epsilon9,epsilon10,
                #epsilon11,epsilon12,epsilon13]


#test
#tau_list = tau_list[::-1]
#x_list = x_list[::-1]

#x:0~1,step size is 0.05
x_list = np.arange(0,1.05,0.05, dtype=np.float64)
#tau:0~1,step size is 0.05
tau_list = np.arange(0,1.05,0.05, dtype=np.float64)

#calculation
start_time = time.time()
household_csv_path = r"csv\9square\rev20_Original_Household_Distribution_100.csv"
#household_csv_path= "csv/9square/rev20_Original_Household_Distribution_100.csv"
initial_household_distribution = read_household_distribution(household_csv_path)


today = datetime.now()
datetime_str = today.strftime("%y-%m-%d %H-%M")
programme_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
base_dir = f"epsilon_{epsilon}_tol={tol}_{programme_name}_{datetime_str}"
utility_dir = os.path.join(base_dir,"utility")
wage_dir = os.path.join(base_dir,"wage")
rent_dir = os.path.join(base_dir,"land_rent")
p_jk_dir = os.path.join(base_dir,"transportation_cost")
population_dir = os.path.join(base_dir,"population")
parameter_map_dir = os.path.join(base_dir,"csv_for_parameter_map")
projection_norm_csv_dir = os.path.join(base_dir,"projection_norm_csv")
for d in [utility_dir,wage_dir,rent_dir,p_jk_dir,population_dir,parameter_map_dir,projection_norm_csv_dir]:
    os.makedirs(d,exist_ok = True)
for x in x_list:
    for tau in tau_list:
        run_one_case(initial_household_distribution,mesh_size,c,x,beta,gamma,tau,epsilon,sH,sF,L_F,delta_bar,psi,theta,theta_reset,m0,tol,p0,utility_dir,wage_dir,rent_dir,p_jk_dir,population_dir,parameter_map_dir,projection_norm_csv_dir)
total_time = time.time() - start_time
print("total_time:",total_time)





# #tau = agglomeration reduction parameter
# tau1 = np.float64(0.05)
# tau2 = np.float64(0.15)
# tau3 = np.float64(0.25)
# tau4 = np.float64(0.35)
# tau5 = np.float64(0.45)
# tau6 = np.float64(0.55)
# tau7 = np.float64(0.65)
# tau8 = np.float64(0.75)
# tau9 = np.float64(0.85)
# tau10 = np.float64(0.95)
# tau11 = np.float64(1)

# #x = expenditure share of composite commodity
# x1 = np.float64(0.05)
# x2 = np.float64(0.15)
# x3 = np.float64(0.25)
# x4 = np.float64(0.35)
# x5 = np.float64(0.45)
# x6 = np.float64(0.55)
# x7 = np.float64(0.65)
# x8 = np.float64(0.75)
# x9 = np.float64(0.85)
# x10 = np.float64(0.95)
# x11 = np.float64(1)