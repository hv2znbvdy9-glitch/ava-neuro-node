# ava-neuro-node

AVA is a dependency-free Python reference implementation for:

- modular square-matrix polynomial evaluation, including a 15×15 G15 reference
  profile over the prime modulus 65,521;
- canonical JSON SHA-256 hash chains with structural and tampering checks; and
- dense neural-network shape, activation, and finite-number validation.

The G15 profile in this repository means matrices of dimension 15 over the
finite field modulo 65,521. This is a documented reference convention, not a
standardized cryptographic construction. Matrix polynomials and unkeyed hash
chains are educational/integrity primitives only; they do not provide
encryption, authentication, or protection against an attacker who can rewrite
the entire chain. Do not use them as a production cryptosystem.

Run the positive and negative test cases from the repository root:

```sh
python -m unittest discover -s tests -v
```
