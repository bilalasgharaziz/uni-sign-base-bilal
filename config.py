# Path to the pre-trained MT5 model
# mt5_path = "google/mt5-base" # Reverted to original mt5-base path
mt5_path = "./pretrained_weight/mt5-base" # Point to local mt5-base directory

# Dataset paths
# label paths
# Store templates for WLASL paths
train_label_paths_template = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.train",
                    "WLASL": "./data/WLASL/labels-{num_classes}.train"
                    }

dev_label_paths_template = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.dev",
                    "WLASL": "./data/WLASL/labels-{num_classes}.dev"
                    }

test_label_paths_template = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.test",
                    "WLASL": "./data/WLASL/labels-{num_classes}.test"
                    }

# video paths
rgb_dirs = {
            "CSL_News": './dataset/CSL_News/rgb_format',
            "CSL_Daily": './dataset/CSL_Daily/sentence-crop',
            "WLASL": "./data/WLASL/rgb_format"
            }

# pose paths
pose_dirs = {
            "CSL_News": './dataset/CSL_News/pose_format',
            "CSL_Daily": './dataset/CSL_Daily/pose_format',
            "WLASL": "./data/WLASL/pose_format"
            }