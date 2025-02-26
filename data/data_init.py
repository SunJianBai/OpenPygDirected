def load_dataset(dataset_name, dataset_path, data_param):
        if dataset_name == "DASBM_GraphCls":
            num_nodes_per_block_mean = data_param["num_nodes_per_block_mean"]
            prob_in_mean = data_param["prob_in_mean"]
            prob_next_mean = data_param["prob_next_mean"]
            prob_out_mean = data_param["prob_out_mean"]            
            dataset = DASBMDataset(
            num_nodes_per_block_mean,
            prob_in_mean,
            prob_next_mean,
            prob_out_mean,
            root=dataset_path
            )
            # 获取划分索引
            train_idx, valid_idx, test_idx = dataset.train_idx, dataset.valid_idx, dataset.test_idx
            # 分别获取train/valid/test-dataset切分
            train_dataset = dataset[train_idx]
            valid_dataset = dataset[valid_idx]
            test_dataset = dataset[test_idx]            
        elif dataset_name == "MalNetTiny":
            # dataset = MalNetTiny(root=dataset_path)
            dataset = MalNetTinyDataset(dataset_path)
            # 获取划分索引
            train_idx, valid_idx, test_idx = dataset.train_idx, dataset.valid_idx, dataset.test_idx
            # 分别获取train/valid/test-dataset切分
            train_dataset = dataset[train_idx]
            valid_dataset = dataset[valid_idx]
            test_dataset = dataset[test_idx]     

        else:
            raise ValueError(f"Dataset {dataset_name} not supported")
