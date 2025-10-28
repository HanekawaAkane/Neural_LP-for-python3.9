import tensorflow.compat.v1 as tf
import numpy as np
from src.model import SimpleLearner
from src.data import Data

# 设置随机种子
tf.set_random_seed(123)
np.random.seed(123)

# 禁用eager execution
tf.disable_eager_execution()

# 模拟命令行参数
class MockOption:
    def __init__(self):
        self.seed = 123
        self.num_step = 3
        self.num_layer = 2
        self.rnn_state_size = 128
        self.no_norm = False
        self.thr = 1e-10
        self.dropout = 0.0
        self.learning_rate = 0.001
        self.accuracy = False
        self.top_k = 1
        self.num_entity = 100
        self.num_operator = 4
        self.query_is_language = False
        self.num_query = 10
        self.query_embed_size = 64

# 测试SimpleLearner的初始化
def test_simple_learner_initialization():
    print("Testing SimpleLearner initialization...")
    option = MockOption()
    try:
        learner = SimpleLearner(option)
        print("✅ SimpleLearner initialized successfully!")
        return True
    except Exception as e:
        print(f"❌ SimpleLearner initialization failed: {e}")
        return False

if __name__ == "__main__":
    print("=== Testing SimpleLearner Model ===")
    test_simple_learner_initialization()
    print("\nTo use the SimpleLearner in your main program, run:")
    print("python src/main.py --dataset family --simple_model")