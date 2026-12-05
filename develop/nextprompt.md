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

## Fechamento operacional e pré-CRAN concluído (2026-12-05)

1. **CI CPU-only em `pydaltoolboxdp`:**
   - [x] `.github/workflows/ci.yml` (commit `ecbc265`) executa `ruff check .`, `pytest`,
     `python -m build`, `twine check dist/*` e smoke test da wheel em Python 3.10–3.13
     (CPU-only via índice `download.pytorch.org/whl/cpu`, `CUDA_VISIBLE_DEVICES=""`).
2. **Tabela de compatibilidade no `daltoolboxdp`:**
   - [x] `README.Rmd`/`README.md` (commit `1376b9e`) com a matriz `pydaltoolboxdp 1.7.707` ↔
     `daltoolboxdp 1.10.717`, os 7 modelos pós-`1.0.0` e `incremental = TRUE`.
3. **Verificação final `--as-cran` dos 5 pacotes R:**
   - [x] `R CMD check --as-cran` (R 4.5.0) em `daltoolbox`, `tspredit`, `harbinger`,
     `daltoolboxdp` e `heimdall`: todos OK, sem ERROR/WARNING. NOTEs residuais só de prazo de
     submissão (`Days since last update`). `V8` 8.3.0 instalado no ambiente local (resolve o
     NOTE de renderização de matemática) e URL do Ipeadata no `tspredit` corrigida para
     `https://www.ipeadata.gov.br/` (commit `d46d286`).

Extra desta sessão: padrão de instalação migrado de `devtools` para `pak` (`pak::pak` nos
READMEs, `pak::local_install` nos `package.R`) nos 5 pacotes R, integrado em `origin`.

## Objetivo da próxima sessão (submissão ao CRAN)

- [ ] submeter ao CRAN os pacotes R prontos (bump de versão de release, `cran-comments.md` e
  `R CMD check --as-cran` final em biblioteca isolada), na ordem de dependência
  (`daltoolbox` → `tspredit`/`harbinger` → `daltoolboxdp`/`heimdall`).

## Autorização obrigatória

- **não fazer** `git commit`, `git push`, release no GitHub nem upload ao PyPI/CRAN sem minha
  autorização explícita; ao concluir as validações locais, apresentar o resumo completo e
  aguardar confirmação.
