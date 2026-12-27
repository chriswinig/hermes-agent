// Cheerio Select 2 and CSS Select 4/5 still call the isTag re-export
// removed in domutils 4. Keep its patched traversal and feed parsers.
import { readFileSync, writeFileSync } from "node:fs";
import { strict as assert } from "node:assert";

const file = new URL("../node_modules/domutils/dist/index.js", import.meta.url);
const source = readFileSync(file, "utf8");
const reexport = 'export { isTag } from "domhandler";';
if (!source.includes(reexport)) {
  writeFileSync(file, reexport + "\n" + source);
}

// Exercise Docusaurus's blog selector after the install, including on repeat runs.
const { load } = await import("cheerio");
assert.equal(load("<article><h2>Title</h2></article>")("article > h2").text(), "Title");
