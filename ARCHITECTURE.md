Model Architecture

1. Encoder
   
The project uses `xlm-roberta-base` as its encoder.
The encoder is evaluated in teacher and student configurations:
- Teacher: 12-layer encoder.
- Student: 6-layer encoder.
The purpose of this comparison is to investigate whether a smaller model retains the contextual information needed for sarcasm detection.

2. Context-Contrastive Gated (CCG) Architecture

The CCG model processes two inputs:
1. Context-pair input: the conversational context together with the target utterance.
2. Target-only input: the target utterance without its conversational context.
   
The shared encoder produces two representations:
- h_pair: representation of the context and target utterance.
- h_tgt: representation of the target utterance alone.
  
A gating mechanism combines these representations.

g = sigmoid (W [h_pair; h_tgt])

z = (g × h_pair) + ((1 - g) × h_tgt)

Here, g controls how much information is taken from each representation, and z is the fused representation used for prediction.

3. Prediction Heads

The architecture uses two prediction heads:

- Sarcasm classification head:** predicts whether the target utterance is sarcastic.
- Context-coherence head:** supports learning whether the conversational context is coherent with the target utterance.

4. Training Objectives

The training setup combines multiple objectives:
- Weighted cross-entropy loss for sarcasm classification.
- Context-coherence classification loss.
- Shuffled-context KL-divergence loss.
- Target-only classification loss.
- Context-faithful distillation loss.
The individual loss contributions are controlled by the corresponding hyperparameters: λ₁, λ₂, λ₃, μ

5. Compression Configurations

The experiments include:

- Full and reduced-depth encoder configurations.
- CCG-based student configurations.
- Fake-quantization variants.
- Dynamic INT8 quantization on CPU.

Fake quantization is treated as a simulated quantization experiment; it should not be interpreted as a real low-bit deployment or speedup measurement. Dynamic INT8 CPU quantization is evaluated separately.

6. Evaluation Conditions

The models are evaluated under four context conditions:
<table>
  <tr>
    <th>Condition</th>
    <th>Description</th>
  </tr>
  <tr>
    <td><code>WITH_CONTEXT</code></td>
    <td>Original conversational context is provided.</td>
  </tr>
  <tr>
    <td><code>SHUFFLED_CONTEXT</code></td>
    <td>Context is shuffled to examine sensitivity to context changes.</td>
  </tr>
  <tr>
    <td><code>NOCTX_AT_TEST</code></td>
    <td>Context is removed during testing.</td>
  </tr>
  <tr>
    <td><code>MASKED_CONTEXT</code></td>
    <td>Context information is masked during testing.</td>
  </tr>
</table>

These conditions help examine whether model predictions depend on useful conversational information.
