class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience            # 可容忍的epoch数
        self.min_delta = min_delta          # 最小改进值
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0