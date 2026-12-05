# Próxima retomada — pydaltoolboxdp / daltoolboxdp

Leia `develop/{planejamento,historico,mapeamento,parity,deploy}.md` antes de agir.

## Estado base validado

- `pydaltoolboxdp` está na versão `1.6.707` (publicada no PyPI e integrada em `origin/main`),
  com 28 classes Deep ++ consolidadas e validadas (107 testes + `ruff` verdes, exemplos Python
  e R renderizados sem erro, gates `reticulate` exatos a `1e-7`, `R CMD check --no-manual` OK).
- `daltoolboxdp` está na versão `1.9.707` (integrada em `origin/main`, com adaptador
  `torch_tab_fttransformer`, `testthat` 38/38 PASS e gate `supervised_reticulate.R` exato a `1e-7`).
- Os repositórios irmãos `daltoolboxdp` (`9a777a0`) e `harbinger` (`f850d98a`) já estão
  integrados em `origin`.
- Pendência menor opcional do marco `1.0.0`: criar workflow de CI CPU-only em
  `.github/workflows/` (`ruff`, `pytest`, `build`, `twine check`, smoke test da wheel em
  Python 3.10–3.13).

## Objetivo da sessão (1 modelo por dia / 1 release menor por modelo)

Implemente **apenas o próximo modelo pendente** da fila abaixo (a menos que eu indique outro)
seguindo todas as regras permanentes e referências registradas em `develop/planejamento.md`:

- [x] `1.1.707` — `TsGru` / `ts_gru` (Séries temporais, base `TsRegSW`)
- [x] `1.2.707` — `TsTcn` / `ts_tcn` (Séries temporais, base `TsRegSW`)
- [x] `1.3.707` — `TsNbeats` / `ts_nbeats` (Séries temporais, base `TsRegSW`)
- [x] `1.4.707` — `TsPatchTst` / `ts_patchtst` (Séries temporais, base `TsRegSW`)
- [x] `1.5.707` — `TorchTabResnet` / `torch_tab_resnet` (Tabular, bases `Classification` / `Regression`)
- [x] `1.6.707` — `TorchTabFtTransformer` / `torch_tab_fttransformer` (Tabular, bases `Classification` / `Regression`)
- [ ] `1.7.707` — `HanTranAd` / `han_tranad` (Detecção de eventos, base `Harbinger`)

## Roteiro obrigatório para o modelo da sessão

1. **Implementação Python (`pydaltoolboxdp`):**
   - implementar a classe sobre o contrato-base correspondente (`TsRegSW`, `Classification`/`Regression` ou `Harbinger`), com PyTorch em CPU por padrão, `seed` opcional, validação/early stopping e históricos consistentes com as classes irmãs;
   - incluir docstring completa com teoria, `References:` (copiadas de `develop/planejamento.md`) e `Porting:`;
   - exportar no pacote e atualizar a versão-alvo da release em `pyproject.toml` e `src/pydaltoolboxdp/__init__.py` somente quando for preparar o empacotamento.
2. **Testes e qualidade (`pydaltoolboxdp`):**
   - adicionar testes de contrato, reprodutibilidade (`seed`), casos de erro e invariantes científicos em CPU;
   - validar `ruff check .` e `pytest` verdes sem warnings inesperados.
3. **Exemplos Python:**
   - criar, executar e renderizar os notebooks de exemplo alinhados ao padrão da família (ex.: univariado e multivariado para séries temporais).
4. **Adaptador R e paridade (`daltoolboxdp`):**
   - implementar o adaptador S3 fino via `reticulate`, documentação `.Rd`, exemplos R correspondentes e gate `reticulate` em `daltoolboxdp/develop/parity/` comprovando paridade exata a `1e-7` (mesma entrada/split/seed);
   - validar o pacote R com `R CMD check --no-manual` em biblioteca isolada.
5. **Empacotamento local:**
   - gerar sdist/wheel (`python -m build`), validar com `twine check dist/*` e rodar smoke test da wheel em venv CPU limpo.
6. **Memória ativa:**
   - atualizar `develop/{planejamento,historico,mapeamento,parity,deploy}.md` e marcar o item concluído neste `develop/nextprompt.md`, deixando o próximo modelo pronto para a sessão seguinte.
7. **Autorização obrigatória:**
   - **não fazer** `git commit`, `git push`, release no GitHub nem upload ao PyPI sem minha autorização explícita; ao concluir as validações locais, apresentar o resumo completo e aguardar confirmação.
