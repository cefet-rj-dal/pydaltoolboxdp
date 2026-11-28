# Próxima retomada — pydaltoolboxdp / daltoolboxdp

O marco Deep ++ 0.6.0 foi publicado no PyPI e enviado ao GitHub em 2026-11-28, e os
repositórios irmãos `daltoolboxdp` (`9a777a0`) e `harbinger` (`f850d98a`) já foram
integrados em `origin`.
Leia `develop/{planejamento,historico,mapeamento,parity,deploy}.md` antes de agir.

## Falta decidir

1. executar o marco `1.0.0` (consolidação estável, CI CPU-only, sem novas funcionalidades),
   conforme detalhado em `develop/planejamento.md`;
2. após a `1.0.0`, iniciar o roadmap de expansão Deep ++ (1 método novo por release:
   `1.1.0` `TsGru`, `1.2.0` `TsTcn`, `1.3.0` `TsNbeats`, `1.4.0` `TsPatchTst`,
   `1.5.0` `TorchTabResnet`, `1.6.0` `TorchTabFtTransformer`, `1.7.0` `HanTranAd`), com
   referências e citações já registradas em `develop/planejamento.md`;
3. manter commit, push e publicação condicionados a autorização explícita.

Estado validado: 57 testes e `ruff` verdes; 36 notebooks Python e 54 fontes R renderizados
sem erro; links renderizados válidos; wheel 0.6.0 testada em venv CPU; todos os gates
reticulate exatos a `1e-7`; pacote R com `R CMD check --no-manual` em status OK. O commit
Python `bfc27d2` está em `origin/main`; wheel e sdist 0.6.0 estão no PyPI e a wheel pública
foi reinstalada sem cache com sucesso.
