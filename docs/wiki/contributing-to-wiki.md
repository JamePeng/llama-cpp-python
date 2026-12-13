# Contributing to the llama-cpp-python Wiki

Write for someone who knows the result they want and may use a coding
assistant to build it. Use everyday language for the goal and exact API
names for the implementation. Find the closest page in
[Quick Navigation](index.md#quick-navigation), then search for the API name
or setting in the repository. Keep the full explanation in one place and
link to it from other pages.

The [schema](SCHEMA.md) defines page coverage and metadata. This guide
covers editing and review for both human and LLM contributors. Write in
English unless the task calls for another language.

## 1. Choose where the change belongs

| What changed? | Where to document it |
| --- | --- |
| A public `Llama` method, argument, default or return value | [Core API](core/Llama.md). Show the common call and how to read its result. |
| A handler, configuration class or extension point | The relevant [module reference](index.md#modules). Explain lifecycle, ownership, reuse and per-request overrides. |
| A native binding or ABI requirement | The [llama.cpp](modules/LlamaCppBindings.md) or [MTMD](modules/MTMDCppBindings.md) bindings page. Describe the Python-visible effect and any rebuild requirement. |
| A workflow spanning several APIs | A [feature guide](index.md#feature-guides). Explain which approach to choose and what changes the result. |
| A particular model, projector, template or launch command | The closest [example](index.md#examples) or the README beside the runnable code. Keep model-specific limits there. |
| A build step or a runtime symptom | [Installation](install.md) for setup, [troubleshooting](troubleshooting.md) for diagnosis and recovery. |
| A discovery or upgrade note | The project [README](../../README.md) for the entry point or [changelog](../../CHANGELOG.md) for the version and migration impact. Link to the maintained guide. |

**Example.** A user wants to ask a second question about a photo. Show how
to keep the image and the first reply in [conversation history](modules/LlamaMultimodal.md#follow-up-questions-about-the-same-media).
Keep projector choices in the [model example](examples/vision/vision-qwen.md)
and the shared request and response format in [`create_chat_completion()`](core/Llama.md#create_chat_completion).

Extend an existing section when readers follow the same steps. Give a
separate page to a task with its own setup, workflow and failure modes.
When splitting a long page, keep a short entry point and update links to
the moved headings. Check for a matching placeholder before creating a file.

## 2. Check API coverage and changes

Start with the affected modules. Compare the current source with both the
Wiki and the last relevant release or reviewed revision. The first comparison
finds missing or stale coverage. The second shows what actually changed.

| Review | What to check |
| --- | --- |
| Classes | Compare public exports and extension points with the classes covered by the Wiki. |
| Members | Check constructors, methods and properties for additions, removals, renames and changes to parameters, defaults or returns. |
| Behavior | Check prerequisites, state changes, ownership, errors and fallbacks even when the signature is unchanged. |
| Affected pages | Search for both old and new names. Correct obsolete calls, tables and links. |

A name match is a starting point. A method used in a snippet may still lack
an explanation. Check aliases and inherited members before marking an API
as removed. Record unrelated gaps separately in review notes.

Trace native features through the Python wrapper and checked-out vendor
implementation. For example, the [chat image loader](modules/LlamaMultimodal.md#image-inputs)
can convert a file before the [native decoder](modules/MTMDCppBindings.md#media-decoding-options)
sees it. State any required library build or model separately.

### Verify the version

For a change that affects callers, identify the first package release that
shipped it. Check the release history and the source at that revision. Use
the [version conventions](SCHEMA.md#version-notes) beside the affected API.
When filling a historical gap, keep the original release date separate from
the page review date.

## 3. Make examples usable

Choose the shortest explanation that lets a reader use a method correctly.

| Reader's question | Suggested format |
| --- | --- |
| What does this accessor return? | One row in a grouped table with the value, units and any special cases. |
| When could this call fail or change later calls? | A short note next to the method with the trigger, consequence and remedy. |
| How do I combine calls or inspect a result? | One focused snippet showing the order and the relevant output. |
| Which settings work for my model? | A link to the model guide or a runnable example with its prerequisites. |

A runnable example includes imports, setup, a call, result inspection and
cleanup. Name the required model, extra assets, dependencies and shell.
Use portable paths such as `/path/to/model/model.gguf` and
`/path/to/reference.wav`. Use the cleanup method the API supports.

A focused snippet can assume an existing object. This one uses a
text-generation model already loaded as `llm` and prints the first completion.

```python
result = llm.create_completion(prompt="Hello,", max_tokens=32)
print(result["choices"][0]["text"])
```

Label pseudocode explicitly. Link to a maintained script for a full
application so readers can run the same code the project maintains.

Use tests to verify edge cases. Describe the behavior once in user terms.
Group repeated test variants by the behavior they establish. Keep test names,
links to test files, raw logs and regression counts in review notes.

Include measurements in an example only when they help readers compare options.
State the baseline, build, hardware, models, inputs, timing boundaries and
aggregation method. See the [Inkling 2 benchmark conditions](examples/vision/vision-inkling2.md#benchmark-conditions).

## 4. Keep navigation current

- **Edit a page.** Follow the [metadata policy](SCHEMA.md#metadata). Update
  `last_updated` only on reviewed pages that changed. Revise the index
  description if the page's scope changed.
- **Add or finish a page.** Include frontmatter for a new class or module
  reference. Add a description to [Quick Navigation](index.md#quick-navigation)
  and a clickable relative path to [Completed pages](index.md#completed-pages).
  Adjust the reading order if helpful. Remove a planned topic only when fully covered.
- **Move or retire a page.** Repair incoming links, anchors and relative
  links inside the page. Check the project README and example READMEs too.

Check that both lists contain the same pages, each listed once per section.
Keep empty placeholders out of navigation. Resolve relative Markdown links
from the file containing them. Avoid local filesystem URLs and double-bracket
wiki links.

### Generate the GitHub Wiki home page

Keep relative links in [`docs/wiki/index.md`](index.md). From the repository
root, run the [index generator](../../scripts/generate_wiki_index.py) with
Python 3.9 or later. It uses only the standard library.

```sh
python scripts/generate_wiki_index.py
```

The script prints the path to `index.md` in a new temporary directory.
Use `-o` or `--output` to choose a file. This PowerShell example writes
`Home.md` to your desktop.

```powershell
python scripts/generate_wiki_index.py -o "$HOME\Desktop\Home.md"
```

The generated copy includes the Wiki logo and welcome message. It points
cross-file links to GitHub's `main` branch and preserves page anchors,
external links and code blocks. If a local target is missing or empty, or
a heading cannot be found, correct the source link and run the script again.

Publishing is manual. Once the linked files are on `main`, open the
[GitHub Wiki home page](https://github.com/JamePeng/llama-cpp-python/wiki),
select **Edit**, paste the generated Markdown, preview it and save.

## 5. Review the change

For a new or changed workflow, read the linked section on its own.

- **As a first-time user**, can I tell what files I need, what to replace,
  how to run one request and how to recognize success?
- **As a coding assistant**, can I find the imports, supported version,
  call order, result fields and cleanup? If a prerequisite is missing,
  does the guide give me a useful check or a link to the remedy?

When a public change affects a workflow, review its guide alongside the
code change. Check that the task link and upgrade notes still lead users
to instructions that apply to their version.

From the repository root, replace `<baseline>` with the relevant tag or
commit and substitute the affected file and symbol. Check both names for a rename.

```sh
git diff '<baseline>' -- llama_cpp/llama_multimodal.py
git grep -n -F 'GenericMTMDChatHandler' -- README.md docs/wiki examples
git diff --check
git diff --cached --check
```

- [ ] The Wiki covers public classes and changed members. Examples use current APIs.
- [ ] Version notes are verified. Historical documentation gaps are identified separately.
- [ ] Shared APIs stay concise. Usage notes, examples and links cover distinct needs.
- [ ] Preview the page. Check heading levels, table width, code fences, spacing and links.
- [ ] Navigation and metadata reflect the edit. Repeated test cases and local logs stay out of the page.
- [ ] The review summary distinguishes static checks, simulated inputs and real
      model runs. Report any unverified behavior. A prose edit alone does not
      require model inference.

For a requested commit message, use a concise English subject describing
the outcome. See the [commit guide](development/git-commit-generation-agent.md)
for the full format. Stage or commit files only when requested.
