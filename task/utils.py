import torch
from ray import train

def instance2item(var):
    return_var = None
    if isinstance(var, torch.Tensor):
        # 确保Tensor是单元素的，否则.item()会报错
        if var.numel() == 1:
            return_var = var.item()
        else:
            raise ValueError("Tensor must be a single element to convert to float.")   
    elif isinstance(var, float) or isinstance(var, int):
        return_var = var 
    else:
        raise TypeError("Unsupported type. Only float and torch.Tensor are accepted.")
    return return_var
def uniform_metric_report(launch_mode , epochs, best_acc_valid, acc_test_when_best_valid, best_valid_epoch_id, loss_train, loss_valid, loss_test, acc_train, acc_valid,  acc_test, ):
    # launch_mode: 0: 1 run, 1: multi runs, 2: ray tune
    if launch_mode == 2:
        train.report({
            "epochs" : epochs,
            "loss_train": loss_train,
            "loss_valid": loss_valid,
            "loss_test": loss_test,
            "acc_train": acc_train,
            "acc_valid": acc_valid,            
            "acc_test": acc_test,
            "best_acc_valid": best_acc_valid,
            "acc_test_when_best_valid":acc_test_when_best_valid,
            "best_valid_epoch_id": best_valid_epoch_id
            }) 
    else:
        print("cur epochs:  ",'Epoch: {:04d}'.format(epochs) ) 
        print("loss: ",'loss_train: {:.6f}'.format(loss_train),'loss_valid: {:.6f}'.format(loss_valid), 'loss_test: {:.6f}'.format(loss_test))
        print("acc", 'acc_valid: {:.6f}'.format(acc_valid), 'acc_test: {:.6f}'.format(acc_test))
