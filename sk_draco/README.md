# sk_draco

A clean room Draco decoder, written from the
[bitstream spec](https://google.github.io/draco/spec/) and checked against the
reference `draco_decoder` rather than its source. It covers what glTF's
`KHR_draco_mesh_compression` uses: triangle meshes in bitstream 2.2,
sequential and Edgebreaker (standard and valence) connectivity, and every
attribute prediction scheme. Output is bit exact with the reference decoder,
including point order, across the Khronos samples and re-encodes at every
compression level.

Like sk_ktx2 it's pure C11 with no GPU work, independent of sk_renderer.

```sh
cmake -S sk_draco -B build/draco -DSK_DRACO_BUILD_TESTS=ON -DSK_DRACO_CORPUS_DIR=$PWD/build/draco_corpus
python3 sk_draco/tests/make_corpus.py build/draco_corpus   # needs draco_encoder/draco_decoder
cmake --build build/draco -j8 && ctest --test-dir build/draco
```

`draco_craft` runs without a corpus. The reference and fuzz runners need one,
and the fuzzer is only meaningful under ASan and UBSan.

## Untrusted files

A Draco header claims its face and point counts up front, and a few bytes can
claim millions. Pass the counts you expect as `draco_limits_t`, glTF's accessor
counts for instance, and anything larger fails with `draco_result_too_large`
before it allocates.

## Notes

Release builds default to `-O2` (`SK_DRACO_RELEASE_O2`): a quarter less code
than `-O3`, as fast on large meshes and about 5% slower on small ones.
Decoding many meshes through one `draco_scratch_t` reuses memory that earlier
decodes already paged in.

Where the reference decoder disagrees with the spec, the code follows the
decoder and says so in a comment: a group's seam stream comes from its data id,
dequantization steps by range over max, closed fans start one face right of
the spec's corner, and seamless meshes refill merged vertex ids.
