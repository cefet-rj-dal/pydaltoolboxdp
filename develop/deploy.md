# Deploy — pydaltoolboxdp

Nenhuma publicação ocorre sem autorização explícita do Eduardo.

## Publicações

- `0.1.0` — publicada no PyPI em 2026-11-27 com autorização explícita; wheel e sdist
  passaram por `twine check`, instalação sem cache e smoke test local.
- `0.2.0` — publicada no PyPI em 2026-11-27 com autorização explícita; wheel e sdist
  passaram por `twine check`, reinstalação pública sem cache e smoke test LSTM local.
- `0.2.1` — correção da instrução de instalação exibida no PyPI, sem mudança de API;
  publicada e reinstalada sem cache em 2026-11-27.
- `0.3.0` — conclui as 14 classes de autoencoder; wheel e sdist passaram por `twine check`,
  foram publicados com autorização explícita e a wheel pública foi reinstalada sem cache
  com smoke tests VAE e AAE em 2026-11-27.
- `0.3.1` — corrige na descrição publicada a marcação residual de 0.3.x como local; wheel
  e sdist foram publicados e a wheel pública foi reinstalada sem cache em 2026-11-27.
- `0.4.0` — adiciona classificação/regressão tabulares e conclui a remoção dos equivalentes
  redundantes no pacote R; wheel e sdist passaram por `twine check`, foram publicados com
  autorização explícita e a wheel pública foi reinstalada sem cache. O gate R/reticulate
  contra `site-packages` permaneceu exato a `1e-7` em 2026-11-27.
- `0.5.0` — adiciona `TorchTsMlp`, `TsConv1D` e `TsLstm`; wheel e sdist passaram por
  `twine check`, foram publicados com autorização explícita e a wheel pública foi instalada
  sem cache em venv isolado. Os três modelos passaram em smoke tests de treino e previsão;
  o pacote R instalado do GitHub usou essa distribuição pública via reticulate em 2026-11-28.
- `0.6.0` — adiciona `HanAutoencoder` e `HcpWaypoint`, completa os exemplos e a matriz de
  maturidade Deep ++; wheel e sdist passaram por `twine check` e foram publicados com
  autorização explícita em 2026-11-28. A wheel pública foi reinstalada sem cache em venv
  CPU e confirmou versão, origem em `site-packages` e importação das novas famílias.
- `0.6.1` — atualiza a dependência mínima para `pyharbinger>=0.17.0` e remove a nota
  obsoleta sobre `ruptures` no `README.md`; `ruff`, 57 testes, paridade R↔Python com
  `harbinger 2.2.767` / `pyharbinger 0.17.0` e `twine check` passaram antes do upload
  autorizado ao PyPI em 2026-11-29.
- `1.0.737` — restaura e parametriza aprendizado incremental (`incremental=True` por padrão;
  `incremental=False` reinicializa do zero) nas 19 classes PyTorch e no `SkclaGb`
  (`GradientBoostingClassifier` com `warm_start=True` e incremento de `n_estimators`),
  adiciona 21 testes unitários em `tests/test_incremental.py` e 5 exemplos executáveis de
  aprendizado incremental; `ruff`, 78 testes e `twine check` validados antes do upload
  autorizado ao PyPI em 2026-12-04 (substituindo a publicação intermediária `1.0.728`
  para aderir à convenção Boeing).
- `1.1.707` — adiciona `TsGru` (com `incremental=True` por padrão), pareada com
  `daltoolboxdp 1.4.707` (`ts_gru`); `ruff`, 84 testes em `pytest`, gate `reticulate` exato
  a `1e-7`, `R CMD check --no-manual` OK, `twine check` e smoke test da wheel em venv CPU
  limpo validados antes do upload autorizado ao PyPI em 2026-12-04.
- `1.2.707` — adiciona `TsTcn` (TCN causal dilatada residual com `incremental=True` por
  padrão), pareada com `daltoolboxdp 1.5.707` (`ts_tcn`); `ruff`, 89 testes em `pytest`,
  gate `reticulate` exato a `1e-7`, `R CMD check --no-manual` OK, `twine check` e smoke
  test da wheel em venv CPU limpo validados antes do upload autorizado ao PyPI em
  2026-12-04.
- `1.3.707` — adiciona `TsNbeats` (N-BEATS genérico e interpretável tendência/sazonalidade
  com `incremental=True` por padrão), pareada com `daltoolboxdp 1.6.707` (`ts_nbeats`);
  `ruff`, 94 testes em `pytest`, gate `reticulate` exato a `1e-7`, `R CMD check --no-manual`
  OK, `twine check` e smoke test da wheel em venv CPU limpo validados antes do upload
  autorizado ao PyPI em 2026-12-04.
- `1.4.707` — adiciona `TsPatchTst` (PatchTST com patches temporais, independência de
  canais e `incremental=True` por padrão), pareada com `daltoolboxdp 1.7.707`
  (`ts_patchtst`); `ruff`, 99 testes em `pytest`, gate `reticulate` exato a `1e-7`,
  `R CMD check --no-manual` OK, `twine check` e smoke test da wheel em venv CPU limpo
  validados antes do upload autorizado ao PyPI em 2026-12-05.
- `1.5.707` — adiciona `TorchTabResnet` (ResNet tabular para classificação e regressão com
  `incremental=True` por padrão), pareada com `daltoolboxdp 1.8.707` (`torch_tab_resnet`);
  `ruff`, 103 testes em `pytest`, gate `reticulate` exato a `1e-7`, `R CMD check
  --no-manual` OK, `twine check` e smoke test da wheel em venv CPU limpo validados antes
  do upload autorizado ao PyPI em 2026-12-05.
- `1.6.707` — adiciona `TorchTabFtTransformer` (FT-Transformer para dados tabulares mistos
  em classificação e regressão com `incremental=True` por padrão), pareada com
  `daltoolboxdp 1.9.707` (`torch_tab_fttransformer`); `ruff`, 107 testes em `pytest`, gate
  `reticulate` exato a `1e-7`, `R CMD check --no-manual` OK, `twine check` e smoke test da
  wheel em venv CPU limpo validados antes do upload autorizado ao PyPI em 2026-12-05.
- `1.7.707` — adiciona `HanTranAd` (TranAD Transformer com reconstrução condicionada ao
  foco de erro e `incremental=True` por padrão), pareada com `daltoolboxdp 1.10.707`
  (`han_tranad`); `ruff`, 111 testes em `pytest`, gate `reticulate` exato a `1e-7`,
  `R CMD check --no-manual` OK, `twine check` e smoke test da wheel em venv CPU limpo
  validados antes do upload autorizado ao PyPI em 2026-12-05.

- `1.10.737` — transforma os aliases `num_epochs` (autoencoders) e `lr` (modelos supervisionados,
  séries temporais e `HanTranAd`) em `@property` sincronizados com `epochs` e `learning_rate`
  entre chamadas incrementais de `fit()`, adicionando testes de regressão em
  `tests/test_incremental.py`; `ruff`, `pytest` e `twine check` validados antes do upload
  autorizado ao PyPI em 2026-12-07.

Checklist por release:

1. atualizar versão em `pyproject.toml` e `src/pydaltoolboxdp/__init__.py`;
2. `ruff check .`;
3. `pytest` em ambiente CPU limpo;
4. executar os gates de paridade da release;
5. gerar e verificar exemplos;
6. `python -m build` e `twine check dist/*`;
7. testar instalação da wheel em venv novo;
8. somente após autorização: upload e verificação do endpoint versionado do PyPI.

O pacote R compatível declara a versão mínima de pydaltoolboxdp e o README registra a matriz
de compatibilidade R↔Python. Isso não substitui autorização explícita para publicar.
