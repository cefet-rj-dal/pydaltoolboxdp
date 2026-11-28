# Próxima retomada — pydaltoolboxdp / daltoolboxdp

O marco Deep ++ 0.6.0 foi publicado no PyPI e enviado ao GitHub em 2026-11-28.
Leia `develop/{planejamento,historico,mapeamento,parity,deploy}.md` antes de agir e preserve
os worktrees locais dos dois repositórios.

## Falta decidir

1. revisar e integrar os worktrees ainda locais de `daltoolboxdp` e `harbinger`;
2. definir o escopo e a versão do próximo marco;
3. manter commit, push e publicação condicionados a autorização explícita.

Estado validado: 57 testes e `ruff` verdes; 36 notebooks Python e 54 fontes R renderizados
sem erro; links renderizados válidos; wheel 0.6.0 testada em venv CPU; todos os gates
reticulate exatos a `1e-7`; pacote R com `R CMD check --no-manual` em status OK. O commit
Python `bfc27d2` está em `origin/main`; wheel e sdist 0.6.0 estão no PyPI e a wheel pública
foi reinstalada sem cache com sucesso.
