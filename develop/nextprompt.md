# Próxima retomada — pydaltoolboxdp / daltoolboxdp

O trabalho técnico do marco Deep ++ está concluído e validado localmente em 2026-11-28.
Leia `develop/{planejamento,historico,mapeamento,parity,deploy}.md` antes de agir e preserve
os worktrees locais dos dois repositórios.

## Falta decidir

1. revisar os diffs de `pydaltoolboxdp` e `daltoolboxdp`;
2. decidir se o próximo corte permanece `0.6.0` ou passa a `0.7.0`;
3. após a decisão, atualizar a versão se necessário e repetir `ruff`, pytest, build,
   `twine check`, instalação isolada, gates reticulate e `R CMD check`;
4. somente com autorização explícita do Eduardo, fazer commit, push e publicação.

Estado validado: 57 testes e `ruff` verdes; 36 notebooks Python e 54 fontes R renderizados
sem erro; links renderizados válidos; wheel 0.6.0 testada em venv CPU; todos os gates
reticulate exatos a `1e-7`; pacote R com `R CMD check --no-manual` em status OK. Não houve
commit, push, release ou upload neste marco.
