import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pytorch_lightning as pl

class RandomForest(pl.LightningModule):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=None, **kwargs):
        super(RandomForest, self).__init__()
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
        self.train_X = None
        self.train_y = None
        weights = None # torch.tensor([1, 1.5, 3, 10], dtype=torch.float)
        self.loss_fn = nn.CrossEntropyLoss(weight=weights)
    
    def training_step(self, batch, batch_idx):
        X, y = batch
        if self.train_X is None:
            self.train_X = X.numpy()
            self.train_y = y.numpy()
        else:
            self.train_X = np.concatenate((self.train_X, X.numpy()), axis=0)
            self.train_y = np.concatenate((self.train_y, y.numpy()), axis=0)
        return {'loss': torch.tensor(0.0)}

    def on_train_epoch_end(self, outputs):
        self.model.fit(self.train_X, self.train_y)
        # TODO: reset self.train_X and self.train_y to None?

    def validation_step(self, batch, batch_idx):
        # get sat_img and mask from batch
        sat_img, mask = batch
        mask = mask.to(torch.float32)
    
        # Flatten or reshape the input images
        batch_size = sat_img.size(0)
        sat_img = sat_img.numpy()
        mask_numpy = mask.numpy()
        # flattened_img = sat_img.view(batch_size, -1)  # Flatten each image into a 1D vector
        # print('shape of numpy sat_img', flattened_img.shape)
        flattened_img = sat_img.reshape(batch_size, -1)
        flattened_mask = mask_numpy.reshape(batch_size, -1)
        # print('shape of flattened_img', flattened_img.shape)
        # print('shape of flattened_mask', flattened_mask.shape)

        if not hasattr(self.model, 'estimators_'):
            self.model.fit(flattened_img, flattened_mask)
        # y_pred = self.model.predict(sat_img.numpy())

        # # make y pred not require gradients bc random forest classifiers dont use gradient computations
        # y_pred = y_pred.detach()

        y_pred = torch.tensor(self.model.predict(flattened_img), dtype=torch.float32)
        # print('y_pred', y_pred.size(), y_pred)
        print('mask', mask)
        mask = mask.reshape(batch_size, -1)

        loss = self.loss_fn(y_pred, mask)
        self.log("validation/loss", loss)

        return loss


    def configure_optimizers(self):
        return None

