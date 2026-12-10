# JOLT Guide for Apache NiFi

[![Read the guide](https://img.shields.io/badge/read-the%20guide-1c7ed6)](https://lucabiscotti.github.io/jolt-guide.github.io/)
[![Open the playground](https://img.shields.io/badge/try-JOLT%20Playground-2f9e44)](https://lucabiscotti.github.io/jolt-guide.github.io/playground.html)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![GitHub stars](https://img.shields.io/github/stars/LucaBiscotti/jolt-guide.github.io?style=social)](https://github.com/LucaBiscotti/jolt-guide.github.io/stargazers)

[![JOLT Guide – learn JOLT for Apache NiFi, then test your specs live in the browser](og-image.png)](https://lucabiscotti.github.io/jolt-guide.github.io/)

A practical, example-driven guide to **JOLT** (JSON-to-JSON transformation) in **Apache NiFi**: the
`JoltTransformJSON` and `JoltTransformRecord` processors, every operation, every wildcard, exercises with
solutions, and an **in-browser playground** that shows, key by key, what your spec reads and writes.

**👉 [Read the guide](https://lucabiscotti.github.io/jolt-guide.github.io/)** ·
**🧪 [Open the JOLT Playground](https://lucabiscotti.github.io/jolt-guide.github.io/playground.html)**

## What you will learn

- **Getting started in NiFi**: where to write a spec, the processor properties, the *Advanced* window.
- **Operations**: `shift`, `default`, `remove`, `sort`, `cardinality`, and the beta operations
  `modify-overwrite-beta` and `modify-default-beta` with their functions (`=concat`, `=split`, `=toInteger`,
  `=size`, `=join`, `=substring`…), including NiFi Expression Language inside a spec.
- **Wildcards**: `*`, `@`, `#`, `&`, `$` explained with small input → spec → output examples.
- **Exercises** with input, expected output and solution.

Every example in the guide has been run through a JOLT engine and checked against its expected output.

## JOLT Playground

Paste an input and a spec, and the playground runs the transformation **in your browser** (nothing is sent to a
server). Click any part of the spec to see which input keys it matches and where it writes in the output. It
comes with every example and exercise of the guide ready to load, and a share link that carries input, spec and
expected output, so you can send a transformation to a colleague.

## Quick example

Rename and move fields with `shift`:

```json
// input
{ "user": { "first": "Ada", "last": "Lovelace" } }

// spec
[ { "operation": "shift", "spec": { "user": { "first": "name", "last": "surname" } } } ]

// output
{ "name": "Ada", "surname": "Lovelace" }
```

[Try it in the playground →](https://lucabiscotti.github.io/jolt-guide.github.io/playground.html)

## Contributing

Found an error or a case the guide does not cover? Open an
[issue](https://github.com/LucaBiscotti/jolt-guide.github.io/issues) or a pull request. If the guide helped you,
a ⭐ helps other NiFi users find it.

## License

The guide is released under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The playground's JOLT engine (`playground/py/pyjolt`) keeps its own license, in that folder.

**Author**: Luca Biscotti
