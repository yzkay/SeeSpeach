import torch
import pandas as pd

# constants
DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)
LABEL_MAP = pd.read_json("data/sign_to_prediction_index_map.json", typ="series").to_dict()
TRAIN_MAP = pd.read_csv("data/train.csv")
MAX_FRAMES = 140
BATCHES = 128
NUM_CLASSES = len(LABEL_MAP)
EARLY_DROP_RATE = .15
LATE_DROP_RATE = .5
MOMENTUM = 0.95
EPOCHS = 100
LR = 4e-3
MP_ORDER = (
    [("face", i) for i in range(468)] +        
    [("left_hand", i) for i in range(21)] +     
    [("pose", i) for i in range(33)] +       
    [("right_hand", i) for i in range(21)]      
)


