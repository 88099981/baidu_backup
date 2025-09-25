# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import division
from __future__ import print_function

import argparse
import six
import os
import time
import random
from typing import Dict
import numpy as np

import paddle
import paddle.nn as nn
from paddle.io import Dataset
from paddle.quantization import QuantConfig
from paddle.quantization import PTQ
from tqdm import tqdm
from PaddleSlim.paddleslim.quant.observers import groupwise
from PaddleSlim.paddleslim.quant.observers import HistObserver, KLObserver, EMDObserver, MSEObserver, AVGObserver
from PaddleSlim.paddleslim.quant.observers import MSEChannelWiseWeightObserver, AbsMaxChannelWiseWeightObserver, GroupWiseWeightObserver

import sys
sys.path.append(os.path.dirname("__file__"))
sys.path.append(
    os.path.join(os.path.dirname("__file__"), os.path.pardir, os.path.pardir))

ACTIVATION_OBSERVERS: Dict[str, type] = {
    'hist': HistObserver,
    'kl': KLObserver,
    'emd': EMDObserver,
    'mse': MSEObserver,
    'avg': AVGObserver,
}

WEIGHT_OBSERVERS: Dict[str, type] = {
    'mse_channel_wise': MSEChannelWiseWeightObserver,
    'abs_max_channel_wise': AbsMaxChannelWiseWeightObserver,
    'group_wise': GroupWiseWeightObserver,
}


class SimpleTransformerBlock(nn.Layer):
    """简单的Transformer块"""
    def __init__(self, hidden_size=8192, num_attention_heads=32, intermediate_size=32768):
        super(SimpleTransformerBlock, self).__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        
        # 自注意力层
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
        # 前馈网络
        self.intermediate = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Linear(intermediate_size, hidden_size)
        
        # 层归一化
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        
        # 激活函数
        self.activation = nn.GELU()
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化所有层的权重"""
        # 初始化线性层
        for layer in [self.query, self.key, self.value, self.intermediate, self.output]:
            # 使用Kaiming初始化（适用于ReLU族激活函数）
            nn.initializer.KaimingUniform()(layer.weight)
            if layer.bias is not None:
                nn.initializer.Constant(0.0)(layer.bias)
        
        # 初始化LayerNorm（通常使用默认初始化即可）
        nn.initializer.Constant(1.0)(self.layer_norm1.weight)
        nn.initializer.Constant(0.0)(self.layer_norm1.bias)
        nn.initializer.Constant(1.0)(self.layer_norm2.weight)
        nn.initializer.Constant(0.0)(self.layer_norm2.bias)

        
    def forward(self, hidden_states, attention_mask=None):
        # 自注意力
        query_layer = self.query(hidden_states)
        key_layer = self.key(hidden_states)
        value_layer = self.value(hidden_states)
        
        # 简化的注意力计算（实际应用中需要更复杂的实现）
        attention_scores = paddle.matmul(query_layer, key_layer.transpose([0, 2, 1]))
        attention_scores = attention_scores / np.sqrt(self.attention_head_size)
        
        if attention_mask is not None:
            if attention_mask.dtype != paddle.float32:
                attention_mask = attention_mask.astype('float32')
            
            # 调整mask的形状和数值
            attention_mask = attention_mask.unsqueeze(1)  # 添加维度
            attention_scores = attention_scores + (1.0 - attention_mask) * -1e9
            
        attention_probs = nn.functional.softmax(attention_scores, axis=-1)
        context_layer = paddle.matmul(attention_probs, value_layer)
        
        # 残差连接和层归一化
        attention_output = self.layer_norm1(hidden_states + context_layer)
        
        # 前馈网络
        intermediate_output = self.intermediate(attention_output)
        intermediate_output = self.activation(intermediate_output)
        layer_output = self.output(intermediate_output)
        
        # 残差连接和层归一化
        layer_output = self.layer_norm2(attention_output + layer_output)
        
        return layer_output


class SimpleNLPModel(nn.Layer):
    """简单的NLP模型，用于演示量化"""
    def __init__(self, vocab_size=30522, hidden_size=8192, num_hidden_layers=6, 
                 max_position_embeddings=512, type_vocab_size=2):
        super(SimpleNLPModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        
        # 嵌入层
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size, )
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        
        self.embedding_layer_norm = nn.LayerNorm(hidden_size)
        self.embedding_dropout = nn.Dropout(0.1)
        
        # Transformer层
        self.encoder_layers = nn.LayerList([
            SimpleTransformerBlock(hidden_size) for _ in range(num_hidden_layers)
        ])
        
        # 输出投影（可选）
        self.output_projection = nn.Linear(hidden_size, hidden_size)

        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        # 初始化嵌入层
        nn.initializer.Normal(mean=0.0, std=0.02)(self.word_embeddings.weight)
        nn.initializer.Normal(mean=0.0, std=0.02)(self.position_embeddings.weight)
        
        # 初始化输出投影层
        nn.initializer.Normal(mean=0.0, std=0.02)(self.output_projection.weight)
        nn.initializer.Constant(0.0)(self.output_projection.bias)
        
        # 初始化LayerNorm
        nn.initializer.Constant(1.0)(self.embedding_layer_norm.weight)
        nn.initializer.Constant(0.0)(self.embedding_layer_norm.bias)
        
    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        # 嵌入查找
        input_shape = input_ids.shape
        seq_length = input_shape[1]
        
        # 词嵌入
        words_embeddings = self.word_embeddings(input_ids)
        
        # 位置嵌入
        position_ids = paddle.arange(seq_length, dtype='int64').unsqueeze(0)
        position_ids = position_ids.expand([input_shape[0], seq_length])
        position_embeddings = self.position_embeddings(position_ids)
        
        # Token类型嵌入
        if token_type_ids is None:
            token_type_ids = paddle.zeros(input_shape, dtype='int64')
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        # 组合嵌入
        embeddings = words_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.embedding_layer_norm(embeddings)
        embeddings = self.embedding_dropout(embeddings)
        
        # 通过Transformer层
        hidden_states = embeddings
        for layer in self.encoder_layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        # 输出投影
        output = self.output_projection(hidden_states)
        
        return output


class DummyNLPDataset(Dataset):
    """用于NLP模型量化的伪数据集"""
    def __init__(self, vocab_size=30522, max_seq_length=128, num_samples=1000):
        super(DummyNLPDataset, self).__init__()
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.num_samples = num_samples
        
    def __getitem__(self, index):
        # 生成伪输入数据
        batch_size = 1  # 每个样本的batch size为1，实际训练时会组合成batch
        input_ids = np.random.randint(0, self.vocab_size, size=[self.max_seq_length]).astype('int64')
        token_type_ids = np.zeros([self.max_seq_length], dtype='int64')
        attention_mask = np.ones([self.max_seq_length], dtype='int64')
        
        # 返回格式与真实NLP数据一致
        return [input_ids, token_type_ids, attention_mask]
    
    def __len__(self):
        return self.num_samples


def test_model_performance(model, dataset, batch_size=4):
    """测试模型性能和推理速度"""
    data_loader = paddle.io.DataLoader(dataset, batch_size=batch_size)
    model.eval()
    
    total_time = 0
    total_batches = 0
    
    with paddle.no_grad():
        for batch in tqdm(data_loader()):
            if isinstance(batch, list):
                # 假设batch是 [input_ids, token_type_ids, attention_mask]
                input_ids, token_type_ids, attention_mask = batch
            else:
                # 如果batch是tuple，第一个元素是inputs
                inputs, _ = batch
                input_ids, token_type_ids, attention_mask = inputs
            
            start_time = time.time()
            
            # 前向传播
            outputs = model(input_ids, token_type_ids, attention_mask)
            
            batch_time = time.time() - start_time
            total_time += batch_time
            total_batches += 1
    
    avg_time_per_batch = total_time / total_batches
    avg_time_per_sample = avg_time_per_batch / batch_size
    
    return avg_time_per_batch, avg_time_per_sample


def calibrate_model(model, dataset, batch_num, batch_size, num_workers=1):
    """模型校准过程"""
    data_loader = paddle.io.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers)

    pbar = tqdm(total=batch_num)
    model.eval()
    
    for idx, batch in enumerate(data_loader()):
        if isinstance(batch, list):
            input_ids, token_type_ids, attention_mask = batch
        else:
            inputs, _ = batch
            input_ids, token_type_ids, attention_mask = inputs
        
        # 前向传播（用于校准）
        with paddle.no_grad():
            model(input_ids, token_type_ids, attention_mask)
        
        pbar.update(1)
        if (batch_num > 0) and (idx + 1 >= batch_num):
            break
    
    pbar.close()


def main():
    # 设置随机种子
    if FLAGS.ce_test:
        seed = 111
        paddle.seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    # 1. 创建简单的NLP模型
    print("Creating simple NLP model...")
    fp32_model = SimpleNLPModel(
        vocab_size=FLAGS.vocab_size,
        hidden_size=FLAGS.hidden_size,
        num_hidden_layers=FLAGS.num_hidden_layers,
        max_position_embeddings=FLAGS.max_seq_length
    )
    fp32_model.eval()
    
    # 如果有预训练权重则加载
    if FLAGS.pretrain_weight and os.path.exists(FLAGS.pretrain_weight):
        print(f"Loading pretrained weights from {FLAGS.pretrain_weight}")
        state_dict = paddle.load(FLAGS.pretrain_weight)
        fp32_model.set_state_dict(state_dict)

    # 2. 创建伪数据集
    print("Creating dummy dataset...")
    dataset = DummyNLPDataset(
        vocab_size=FLAGS.vocab_size,
        max_seq_length=FLAGS.max_seq_length,
        num_samples=FLAGS.quant_batch_num * FLAGS.quant_batch_size * 2  # 用于测试和校准
    )

    # 3. 测试FP32模型性能
    print("Testing FP32 model performance...")
    fp32_batch_time, fp32_sample_time = test_model_performance(
        fp32_model, dataset, FLAGS.quant_batch_size)
    
    print(f"\033[31mFP32 Model - Batch time: {fp32_batch_time*1000:.2f}ms, "
          f"Sample time: {fp32_sample_time*1000:.2f}ms\033[0m")

    # 4. 配置量化
    activation_observer = ACTIVATION_OBSERVERS[FLAGS.activation_observer]()
    weight_observer = WEIGHT_OBSERVERS['group_wise'](group_size=128)

    config = QuantConfig(weight=None, activation=None)
    
    # 为NLP模型常见层类型配置量化
    config.add_type_config(
        nn.Linear,
        activation=activation_observer,
        weight=weight_observer)
    
    config.add_type_config(
        nn.Embedding,
        weight=weight_observer)
    
    config.add_type_config(
        nn.LayerNorm,
        activation=activation_observer)
    
    ptq = PTQ(config)
    quant_model = ptq.quantize(fp32_model)

    # 5. 校准
    print("Starting PTQ calibration...")
    calibrate_model(
        quant_model,
        dataset,
        FLAGS.quant_batch_num,
        FLAGS.quant_batch_size)

    # 6. 转换量化模型
    infer_model = ptq.convert(quant_model, inplace=True)

    # 7. 测试量化后模型性能
    print("Testing quantized model performance...")
    quant_batch_time, quant_sample_time = test_model_performance(
        infer_model, dataset, FLAGS.quant_batch_size)
    
    print(f"\033[31mQuantized Model - Batch time: {quant_batch_time*1000:.2f}ms, "
          f"Sample time: {quant_sample_time*1000:.2f}ms\033[0m")
    
    # 计算加速比
    speedup_batch = fp32_batch_time / quant_batch_time
    speedup_sample = fp32_sample_time / quant_sample_time
    
    print(f"\033[32mSpeedup - Batch: {speedup_batch:.2f}x, Sample: {speedup_sample:.2f}x\033[0m")

    # 8. 保存量化模型
    if FLAGS.save_quantized_model:
        # 创建输入规格
        dummy_input = [
            paddle.static.InputSpec(
                shape=[1, FLAGS.max_seq_length], dtype='int64', name='input_ids'),
            paddle.static.InputSpec(
                shape=[1, FLAGS.max_seq_length], dtype='int64', name='token_type_ids'),
            paddle.static.InputSpec(
                shape=[1, FLAGS.max_seq_length], dtype='int64', name='attention_mask')
        ]
        
        save_path = os.path.join(FLAGS.output_dir, "nlp_quantized_model")
        paddle.jit.save(infer_model, save_path, dummy_input)
        print(f"Quantized model saved to: {save_path}")
        
        # 保存FP32模型用于对比
        fp32_save_path = os.path.join(FLAGS.output_dir, "nlp_fp32_model")
        paddle.jit.save(fp32_model, fp32_save_path, dummy_input)
        print(f"FP32 model saved to: {fp32_save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("Quantization for Simple NLP Models")

    # 模型配置
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=8192,
        help="hidden size of the model")
    
    parser.add_argument(
        "--num_hidden_layers",
        type=int,
        default=6,
        help="number of hidden layers")
    
    parser.add_argument(
        "--pretrain_weight",
        type=str,
        default=None,
        help="path to pretrained weights")

    # 数据配置
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=30522,
        help="vocabulary size")
    
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=128,
        help="maximum sequence length")

    # 量化配置
    parser.add_argument(
        "--activation_observer",
        default='mse',
        type=str,
        choices=ACTIVATION_OBSERVERS.keys(),
        help="activation observer type")
    
    parser.add_argument(
        "--weight_observer",
        default='abs_max_channel_wise',
        choices=WEIGHT_OBSERVERS.keys(),
        type=str,
        help="weight observer type")

    # 校准配置
    parser.add_argument(
        "--quant_batch_num",
        default=10,
        type=int,
        help="number of batches for quantization calibration")
    
    parser.add_argument(
        "--quant_batch_size",
        default=4,
        type=int,
        help="batch size for quantization calibration")
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default='./output',
        help="output directory for quantized models")
    
    parser.add_argument(
        "--save_quantized_model",
        action='store_true',
        default=True,
        help="whether to save quantized model")
    
    parser.add_argument(
        '--ce_test',
        action='store_true',
        default=False,
        help="whether to CE test")

    FLAGS = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(FLAGS.output_dir, exist_ok=True)
    
    print("-----------  Configuration Arguments -----------")
    for arg, value in sorted(six.iteritems(vars(FLAGS))):
        print("%s: %s" % (arg, value))
    print("------------------------------------------------")
    
    main()