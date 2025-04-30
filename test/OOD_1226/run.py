import os


models = ["digcl"]
# datasets = ["coraml", "citeseerdir", "tolokers", "wikics", "amazon-computers", "chameleonfilterdir", 
#              "squirrelfilterdir", "actor", "roman-empire", "amazon-rating", "arxivdir"]
datasets = ["coraml"]
             
for dataset in datasets:
    for model in models:
        #os.system(f"python dirw_optuna.py --data_name {dataset} --model_name {model} --gpu_id 3")
        
         os.system(f"python main_node.py --data_name {dataset} --model_name {model}")
        # os.system(f"python main_node.py --data_name {dataset} --model_name {model} --normalize_times 5")
