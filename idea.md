idea: compressive mapping between prefix-free codes.

generalizes the basic use case:

- from a sample corpus of text, detive an n-gram markov model
- compile into a tree of prefix-free codes (e.g. huffman tree)
- compile into a high performance, bi-directional codec
- use codec for compression and analysis

this generlizes to support modern charsets, llm tokenzers, and sort-preserving prefix codes

should be rust with a cli and also linkable library api
