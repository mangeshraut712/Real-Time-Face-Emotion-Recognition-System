import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const dialogs = [...html.matchAll(/<dialog\b([^>]*)>([\s\S]*?)<\/dialog>/g)];

for (const [id, title] of [
  ["notes", "Project notes"],
  ["experiment", "Which regions change the score?"],
]) {
  test(`${id} dialog references its visible heading as its accessible name`, () => {
    const matches = dialogs.filter(
      ([, attrs]) => attrs.match(/\sid="([^"]+)"/)?.[1] === id,
    );
    assert.equal(matches.length, 1, `Expected one ${id} dialog`);
    const [, attributes, body] = matches[0];
    const label = attributes.match(/\saria-labelledby="([^"]+)"/)?.[1];
    assert.ok(label, `${id} dialog must reference its heading`);
    const heading = body.match(/<h2\b[^>]*\sid="([^"]+)"[^>]*>([^<]+)<\/h2>/);
    assert.ok(heading, `${id} dialog must have a heading with an ID`);
    assert.equal(label, heading[1]);
    assert.equal(heading[2].trim(), title);
  });
}
