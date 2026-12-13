-- Discord attachment URLs include expiring signature query parameters
-- (e.g. ?ex=...&is=...&hm=...). Store the canonical URL only.
UPDATE attachments
SET url = substr(url, 1, instr(url, '?') - 1)
WHERE url IS NOT NULL AND instr(url, '?') > 0;
