# Planejamento — pydaltoolboxdp (Deep ++)

Documento vivo: contém somente o que falta e as regras que valem para qualquer entrega. O
concluído vai para `historico.md`; a correspondência R↔Python fica em `mapeamento.md`; o
protocolo de validação, em `parity.md`.

Não há itens de desenvolvimento pendentes: o marco `1.0.0` e os 7 modelos do roadmap
pós-`1.0.0` foram concluídos, assim como o fechamento operacional (CI, matriz de
compatibilidade e `R CMD check --as-cran` dos 5 pacotes R). Ver `historico.md`. As seções
abaixo registram o padrão de entrega de novos modelos e as regras permanentes.

## Padrão de entrega — Expansão Deep ++ (1 método novo por release)

Regra de entrega: cada método novo corresponde a uma release menor dedicada no padrão
Boeing (`1.1.707`, `1.2.707`, ...), nasce em `pydaltoolboxdp` com adaptador fino
`reticulate` em `daltoolboxdp`, testes de contrato/qualidade em CPU, suporte a aprendizado
incremental (`incremental=True` quando aplicável), exemplos alinhados R↔Python, gate
`reticulate` a `1e-7` e `References:` completas na docstring da classe.

## Regras permanentes

- Bug em qualquer lado: localizar nos dois; pedir confirmação antes de corrigir o R.
- Toda classe: teoria + `References:` + `Porting:` com fidelidade evidenciada.
- Mesma entrada/split/seed nos dois lados; “aproximado” exige evidência.
- PyTorch roda em CPU por padrão; CUDA é teste opcional, nunca requisito do CI.
- Mudanças em repositórios irmãos atualizam a memória ativa deles no mesmo marco.
- Sem upload PyPI, push ou release sem autorização explícita.
