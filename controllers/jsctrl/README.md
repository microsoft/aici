# JsCtrl

This crate implements AI Controller Interface by embedding 
[QuickJS](https://bellard.org/quickjs/) (JavaScript (ES2023) interpreter)
via [rquickjs](https://github.com/DelSkayn/rquickjs)
in a Wasm module together with native
primitives for specific kinds of output constraints:
fixed token output, regexps, LR(1) grammars, substring constrains etc.
JavaScript code is typically only used lightly, for gluing the primitives together,
and thus is not performance critical.

There are [some sample scripts](./samples/) available.
The scripts use the [aici module](./samples/aici-types.d.ts) to communicate with the AICI runtime
and use the native constraints.

This is quite similar to [PyCtrl](../pyctrl/README.md) but with JavaScript instead of Python.
It is also smaller, at 1.3MiB without regex and CFG, 1.8MiB with regex, and 3.3MiB with regex and CFG.
For comparison, pyctrl is 14MiB.
Also, the [PyCtrl samples](../pyctrl/samples/) translate 1:1 to JsCtrl.

## Usage

To run a JsCtrl sample use:

```bash
../../aici.sh run samples/hello.js
```

If you write your sample in TypeScript, compile it first with `tsc -p samples`.

If you want to build the interpreter yourself, use:

```bash
../../aici.sh run --build . samples/hello.js
```

You will see the console output of the program.

## Getting started with `aici jsinit`

`aici jsinit` scaffolds a folder for writing JsCtrl scripts:

```bash
mkdir my-ctrl
cd my-ctrl
aici jsinit
```

This creates `tsconfig.json`, `aici-types.d.ts` (type definitions for the JsCtrl API, used for IntelliSense), and a `hello.js` sample. Pass `--force` to overwrite existing files.

Then run the sample (`.js` files default to the JsCtrl controller):

```bash
aici run hello.js
```

## Examples

These mirror the [PyCtrl examples](../pyctrl/README.md), translated to JavaScript.

### Generating text

```js
import { $, gen, genTokens, setVar } from "aici"

async function sample() {
    // initialization code
    console.log("I'm going in the logs!")
    // ... more initialization code, it has a long time limit
    // here we're out of initialization code - the time limits are tight

    // This appends the exact string to the output; similar to adding it to the prompt
    await $`The word 'hello' in French is`

    // generate text (tokens) matching the regex
    const french = await gen({ regex: / "[^"]+"/, maxTokens: 5 })
    // set a shared variable (they are returned as JSON and are useful with fork())
    setVar("french", french)

    await $` and in German`
    // shorthand for the above
    await gen({ regex: / "[^"]+"/, storeVar: "german" })

    await $`\nFive`
    // generates one of the strings
    // genTokens() and gen() are the same, except for return type
    await genTokens({ options: [" pounds", " euros", " dollars"] })
}

start(sample)
```

### Backtracking

`Label` marks a position in the generated sequence; `fixedAfter()` replaces
everything that follows it. This is the equivalent of `FixedTokens(..., following=...)`
in PyCtrl.

```js
import { $, genTokens, Label } from "aici"

async function backtracking() {
    await $`The word 'hello' in`
    // mark the current position
    const l = new Label()
    // append text after the label
    await l.fixedAfter(" French is")
    await genTokens({ regex: / "[^"]+"/, storeVar: "french", maxTokens: 5 })
    // now again append text at the label - the LLM forgets the French word
    await l.fixedAfter(" German is")
    await genTokens({ regex: / "[^"]+"/, storeVar: "german", maxTokens: 5 })
}

start(backtracking)
```

### Forking

The generation process can be forked into multiple branches, which communicate
through shared variables.

```js
import { $, genTokens, fork, waitVars } from "aici"

async function forking() {
    await $`The word 'hello' in`
    // fork into three branches
    const id = await fork(3)
    if (id === 0) {
        // in the first branch, wait for the other two branches to finish
        const vars = await waitVars("french", "german")
        const french = vars[0].decode()
        const german = vars[1].decode()
        // append some text, based on what the other branches did
        await $`${french} is the same as ${german}.`
        // and then generate some tokens
        await genTokens({ maxTokens: 5 })
    } else if (id === 1) {
        await $` German is`
        await genTokens({ regex: / "[^"]+"/, storeVar: "german", maxTokens: 5 })
    } else if (id === 2) {
        await $` French is`
        await genTokens({ regex: / "[^"]+"/, storeVar: "french", maxTokens: 5 })
    }
}

start(forking)
```

### Tokens, bytes, and strings

`gen()` returns a string (possibly with Unicode replacement characters `�`),
while `genTokens()` returns `Token[]`. Shared variables and the values returned by
`waitVars()` are byte buffers (`Uint8Array`); use `.decode()` to turn one into a
string, and `String.toBuffer()` to go the other way.

