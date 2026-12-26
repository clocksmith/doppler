import assert from 'node:assert/strict';
import { readUncheckedImplementations, typeDebtGrowth } from '../../tools/lib/source-type-debt.js';

const debt = (uncheckedImplementations, declarationAnyCounts = {}) => ({ uncheckedImplementations, declarationAnyCounts });
const base = debt(['src/a.js', 'src/b.js'], { 'src/a.d.ts': 2 });

assert.deepEqual(typeDebtGrowth(base, base), []);
assert.deepEqual(typeDebtGrowth(debt(['src/a.js']), base), [], 'a module may leave the list');
assert.deepEqual(typeDebtGrowth(debt(['src/a.js', 'src/moved/b.js']), base), [], 'an unchecked module may move');
assert.match(typeDebtGrowth(debt(['src/a.js', 'src/b.js', 'src/new.js']), base).join(), /grew from 2 to 3: src\/new\.js/);
assert.match(typeDebtGrowth(debt([], { 'src/a.d.ts': 3 }), base).join(), /any debt grew: src\/a\.d\.ts \(3\)/);
assert.match(typeDebtGrowth(debt([], { 'src/new.d.ts': 1 }), base).join(), /any debt grew: src\/new\.d\.ts \(1\)/);
assert.ok(readUncheckedImplementations(process.cwd()).size > 0);

console.log('source-type-debt.test: ok');
