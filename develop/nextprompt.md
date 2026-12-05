# Próxima retomada — pydaltoolboxdp / daltoolboxdp

Leia `develop/{planejamento,historico,mapeamento,parity,deploy}.md` antes de agir.

## Estado base validado

- `pydaltoolboxdp` está na versão `1.7.707` (publicada no PyPI e integrada em `origin/main`),
  com 29 classes Deep ++ consolidadas e validadas (111 testes + `ruff` verdes, exemplos Python
  e R renderizados sem erro, gates `reticulate` exatos a `1e-7`, `R CMD check --no-manual` OK).
- `daltoolboxdp` está na versão `1.10.717` (integrada em `origin/main`, com `UFCIRJ` como `cph`,
  `han_tranad`, `testthat` 41/41 PASS e gates `reticulate` exatos a `1e-7`).
- Todos os 10 repositórios em `C:\Git\dal` foram atualizados institucionalmente (`CEFET/RJ` →
  `UFCIRJ` / *Federal University of Science and Innovation of Rio de Janeiro*) e sincronizados
  em `origin` (`daltoolbox 1.4.727`, `harbinger 2.2.777`, `tspredit 2.0.767`, `daltoolboxdp
  1.10.717`, `heimdall 1.5.727`, `pyharbinger 1.0.737`, `pytspredit 1.0.737`, `pydaltoolbox
  1.0.727`, `dalheimdall 1.0.727`, `pydaltoolboxdp 1.7.707`).

## Roadmap pós-`1.0.0` concluído (7/7 modelos Deep ++ pareados)

- [x] `1.1.707` — `TsGru` / `ts_gru` (Séries temporais, base `TsRegSW`)
- [x] `1.2.707` — `TsTcn` / `ts_tcn` (Séries temporais, base `TsRegSW`)
- [x] `1.3.707` — `TsNbeats` / `ts_nbeats` (Séries temporais, base `TsRegSW`)
- [x] `1.4.707` — `TsPatchTst` / `ts_patchtst` (Séries temporais, base `TsRegSW`)
- [x] `1.5.707` — `TorchTabResnet` / `torch_tab_resnet` (Tabular, bases `Classification` / `Regression`)
- [x] `1.6.707` — `TorchTabFtTransformer` / `torch_tab_fttransformer` (Tabular, bases `Classification` / `Regression`)
- [x] `1.7.707` — `HanTranAd` / `han_tranad` (Detecção de eventos, base `Harbinger`)

## Objetivo da próxima sessão (fechamento operacional e pré-CRAN)

1. **CI CPU-only em `pydaltoolboxdp`:**
   - [ ] criar `.github/workflows/ci.yml` executando `ruff check .`, `pytest`, `python -m build`,
     `twine check dist/*` e smoke test da wheel em Python 3.10–3.13 (CPU-only, sem exigir CUDA).
2. **Tabela de compatibilidade no `daltoolboxdp`:**
   - [ ] atualizar `daltoolboxdp/README.Rmd` e regenerar `daltoolboxdp/README.md` refletindo a
     matriz de compatibilidade atual (`pydaltoolboxdp 1.7.707` ↔ `daltoolboxdp 1.10.717`),
     incluindo os 7 novos modelos (`ts_gru`, `ts_tcn`, `ts_nbeats`, `ts_patchtst`,
     `torch_tab_resnet`, `torch_tab_fttransformer`, `han_tranad`) e `incremental = TRUE`.
3. **Verificação final `--as-cran` dos 5 pacotes R:**
   - [ ] rodar `R CMD build` (incluindo vignettes no `heimdall`) e `R CMD check --as-cran` em
     `daltoolbox`, `tspredit`, `harbinger`, `daltoolboxdp` e `heimdall`, confirmando status
     limpo antes da submissão ao CRAN.
4. **Autorização obrigatória:**
   - **não fazer** `git commit`, `git push`, release no GitHub nem upload ao PyPI sem minha
     autorização explícita; ao concluir as validações locais, apresentar o resumo completo e
     aguardar confirmação.
