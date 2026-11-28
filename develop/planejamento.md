# Planejamento — pydaltoolboxdp (Deep ++)

Documento vivo: contém somente o que falta. O concluído vai para `historico.md`; a
correspondência R↔Python fica em `mapeamento.md`; o protocolo de validação, em `parity.md`.

## Marco `1.0.0` — Consolidação estável (sem novas funcionalidades)

- congelar a API pública das 22 classes Deep ++ já validadas (nenhum método novo entra na
  `1.0.0`);
- adicionar CI CPU-only em `.github/workflows/` (`ruff`, `pytest`, `python -m build`,
  `twine check` e smoke test da wheel) cobrindo Python 3.10–3.13;
- promover `Development Status :: 5 - Production/Stable` em `pyproject.toml`, revisar
  `README.md`, docstrings e matriz de compatibilidade R↔Python, e alinhar a versão mínima
  no `daltoolboxdp`.

## Roadmap pós-`1.0.0` — Expansão Deep ++ (1 método novo por release)

Regra de entrega: cada método novo corresponde a uma release menor dedicada (`1.1.0`,
`1.2.0`, ...), nasce em `pydaltoolboxdp` com adaptador fino `reticulate` em `daltoolboxdp`,
testes de contrato/qualidade em CPU, exemplos alinhados R↔Python, gate `reticulate` a `1e-7`
e `References:` completas na docstring da classe.

### `1.1.0` — `TsGru` / `ts_gru` (Séries temporais, base `TsRegSW`)
- **Escopo:** rede recorrente GRU para previsão one-step e recursiva multi-step (univariada e
  multivariada), alternativa mais leve ao `TsLstm`.
- **Referências:**
  - Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., &
    Bengio, Y. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for
    Statistical Machine Translation*. Proceedings of the 2014 Conference on Empirical Methods
    in Natural Language Processing (EMNLP), pp. 1724–1734.
  - Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). *Empirical Evaluation of Gated
    Recurrent Neural Networks on Sequence Modeling*. NeurIPS 2014 Workshop on Deep Learning
    (arXiv:1412.3555).

### `1.2.0` — `TsTcn` / `ts_tcn` (Séries temporais, base `TsRegSW`)
- **Escopo:** Temporal Convolutional Network com convoluções causais dilatadas e conexões
  residuais para janelas longas.
- **Referências:**
  - Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An Empirical Evaluation of Generic
    Convolutional and Recurrent Networks for Sequence Modeling*. arXiv:1803.01271.

### `1.3.0` — `TsNbeats` / `ts_nbeats` (Séries temporais, base `TsRegSW`)
- **Escopo:** arquitetura N-BEATS com blocos de backcast/forecast residuais (pilha genérica e
  interpretável de tendência/sazonalidade).
- **Referências:**
  - Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020). *N-BEATS: Neural basis
    expansion analysis for interpretable time series forecasting*. International Conference on
    Learning Representations (ICLR 2020).

### `1.4.0` — `TsPatchTst` / `ts_patchtst` (Séries temporais, base `TsRegSW`)
- **Escopo:** Transformer baseado em patches temporais com independência de canais para
  previsão de horizontes mais longos.
- **Referências:**
  - Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth
    64 Words: Long-term Forecasting with Transformers*. International Conference on Learning
    Representations (ICLR 2023).
  - Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł.,
    & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information
    Processing Systems (NeurIPS 2017), 30.

### `1.5.0` — `TorchTabResnet` / `torch_tab_resnet` (Tabular, bases `Classification` / `Regression`)
- **Escopo:** arquitetura ResNet tabular com blocos residuais densos, normalização e dropout
  como baseline profundo moderno para dados tabulares.
- **Referências:**
  - Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
    Learning Models for Tabular Data*. Advances in Neural Information Processing Systems
    (NeurIPS 2021), 34.
  - He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image
    Recognition*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
    Recognition (CVPR 2016), pp. 770–778.

### `1.6.0` — `TorchTabFtTransformer` / `torch_tab_fttransformer` (Tabular, bases `Classification` / `Regression`)
- **Escopo:** Feature Tokenizer + Transformer para dados tabulares mistos (numéricos e
  categóricos).
- **Referências:**
  - Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
    Learning Models for Tabular Data*. Advances in Neural Information Processing Systems
    (NeurIPS 2021), 34.

### `1.7.0` — `HanTranAd` / `han_tranad` (Detecção de eventos, base `Harbinger`)
- **Escopo:** detector profundo de anomalias em séries temporais baseado em Transformer com
  reconstrução condicionada ao foco de erro.
- **Referências:**
  - Tuli, S., Casale, G., & Jennings, N. R. (2022). *TranAD: Deep Transformer Networks for
    Anomaly Detection in Multivariate Time Series Data*. Proceedings of the VLDB Endowment,
    15(6), 1201–1214.

## Regras permanentes

- Bug em qualquer lado: localizar nos dois; pedir confirmação antes de corrigir o R.
- Toda classe: teoria + `References:` + `Porting:` com fidelidade evidenciada.
- Mesma entrada/split/seed nos dois lados; “aproximado” exige evidência.
- PyTorch roda em CPU por padrão; CUDA é teste opcional, nunca requisito do CI.
- Mudanças em repositórios irmãos atualizam a memória ativa deles no mesmo marco.
- Sem upload PyPI, push ou release sem autorização explícita.
