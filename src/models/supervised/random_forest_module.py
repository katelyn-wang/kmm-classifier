import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torchmetrics
import pytorch_lightning as pl
import joblib

class RandomForest(pl.LightningModule):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, 
                 random_state=None, max_features=None, bootstrap=True, fit_frequency=25, criterion="gini", 
                 **kwargs):
        
        super(RandomForest, self).__init__()

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            # max_features=max_features,    # sometimes hangs when I uncomment this?
            bootstrap=bootstrap,
            criterion=criterion,
            random_state=random_state,
            warm_start=True
        )
        self.train_X = None
        self.train_y = None

        weights = None # torch.tensor([1, 1.5], dtype=torch.float)
        self.loss_fn = nn.CrossEntropyLoss(weight=weights)
        self.accuracy = torchmetrics.Accuracy(task="binary", num_classes=2)

        self.automatic_optimization=False
        self.training_step_count = 0
        self.n_estimators = n_estimators
        self.total_estimators = n_estimators    # incrementally update number of estimators at each fit
        self.fit_frequency = fit_frequency

        self.agg_val_accuracy = 0
        self.num_val_steps = 0
    
    def training_step(self, batch, batch_idx):
        X, y = batch
        y = y.to(torch.float32) # check if y has to be float. Can it be int?
        if self.train_X is None:
            self.train_X = X.numpy()
            self.train_y = y.numpy()
        else:
            self.train_X = np.concatenate((self.train_X, X.numpy()), axis=0)
            self.train_y = np.concatenate((self.train_y, y.numpy()), axis=0)

        self.training_step_count += 1
        if self.training_step_count % self.fit_frequency == 0:
            print('fitting after', self.fit_frequency, 'steps')

            batch_size = self.train_X.shape[0]
            flattened_train_X = self.train_X.reshape(batch_size, -1)
            flattened_train_y = self.train_y.reshape(batch_size, -1)

            # increase n_estimators
            self.total_estimators += self.n_estimators    # can experiment with how many additional estimators
            self.model.set_params(n_estimators = self.total_estimators)

            self.model.fit(flattened_train_X, flattened_train_y)
            self.train_X = None
            self.train_y = None

            # calculate training accuracy
            X_flattened = X.numpy().reshape(X.shape[0], -1)
            y_pred_train = torch.tensor(self.model.predict(X_flattened), dtype=torch.float32, requires_grad=True)
            y_pred_train = y_pred_train.reshape(X.shape[0], y.shape[1], y.shape[2])

            accuracy_train = self.accuracy(y_pred_train, y)
            print(f'Training Accuracy: {accuracy_train:.4f}')
            self.log("training/accuracy", accuracy_train, on_step=True)

        return {'loss': torch.tensor(0.0)}

    # def on_train_epoch_end(self, outputs):
    #     self.model.fit(self.train_X, self.train_y)
    #     # TODO: reset self.train_X and self.train_y to None?

    def validation_step(self, batch, batch_idx):
        # get sat_img and mask from batch
        sat_img, mask = batch
        mask = mask.to(torch.float32)
    
        # Flatten or reshape the input images
        batch_size = sat_img.size(0)
        sat_img = sat_img.numpy()
        mask_numpy = mask.numpy()

        flattened_img = sat_img.reshape(batch_size, -1)
        flattened_mask = mask_numpy.reshape(batch_size, -1)

        if not hasattr(self.model, 'estimators_'):
            self.model.fit(flattened_img, flattened_mask)

        y_pred = torch.tensor(self.model.predict(flattened_img), dtype=torch.float32, requires_grad=True)

        # reshape y_pred to match the shape of mask
        y_pred = y_pred.reshape(batch_size, mask.shape[1], mask.shape[2])

        # print('mask', mask)
        # print("pred", y_pred)

        loss = self.loss_fn(y_pred, mask)
        self.log("validation/loss", loss, on_step=True)

        accuracy = self.accuracy(y_pred, mask)
        print(f'Validation Accuracy: {accuracy:.4f}')
        self.log("validation/accuracy", accuracy, on_step=True)

        # to keep track of overall accuracy
        self.num_val_steps += 1
        self.agg_val_accuracy += accuracy

        return loss


    def configure_optimizers(self):
        return None
    
    # def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure= None):
    #     print("custom optimizer running")
    #     return
    
    # def backward(self, loss):
    #     print("trying to go backwards")
    #     return

    def forward(self, X):
        # needed to add this to get predictions for evaluate in restitch_plot

        X = torch.nan_to_num(X)
        X = X.to(torch.float32)

        # Flatten the input X
        batch_size = X.shape[0]
        X_flat = X.reshape(batch_size, -1)
        
        # Get predictions
        predictions = self.model.predict(X_flat)
        
        # Convert predictions to a tensor and reshape appropriately
        predictions_tensor = torch.tensor(predictions, dtype=torch.float32).view(1,1,8,8)
        
        return predictions_tensor
    

    def save_model(self, path):
        joblib.dump(self.model, path)

    def load_model(self, path):
        self.model = joblib.load(path)

    def avg_val_accuracy(self):
        return self.agg_val_accuracy / self.num_val_steps