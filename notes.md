ecar improvement to enable efficient block-reading of file indexes:

reserve incremental blocks of 1kb for file names; compressed as normal using the filename index codec (note: this provides a more appropriate usage of lz77 in name index compression)
this then allows the name sequence to be encoded seperately from the main data, improving efficiency. new 1-kb blocks are allocated automatically on the stream whenever the previous one is filled.
the data blocks are still a length delimited ordered list, aligned with the file index. this does require more complex reading logic, but the behavior over block access is much more efficient

