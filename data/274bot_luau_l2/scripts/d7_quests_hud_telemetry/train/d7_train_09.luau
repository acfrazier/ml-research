manifest {
    apiVersion = 2,
    name = "Multi-Quest Progress Ledger",
    version = "1.0.0",
    author = "ledger-dev",
    description = "Audits a list of quests and queries detailed progress for unfinished rows.",
    category = "Quests",
    tags = { "quests", "ledger", "progress" },
    settings = {
        quests = { type = "string", default = "Cook's Assistant,Dragon Slayer,Lost City", label = "Quest list (CSV)" },
    },
    capabilities = {},
}

local ledger: { { name: string, tab: string, stage: string, flags: number, journal: boolean } } = {}

local function splitCsv(raw: string): { string }
    local out = {}
    for part in string.gmatch(raw, "[^,]+") do
        local trimmed = string.match(part, "^%s*(.-)%s*$")
        if trimmed ~= nil and trimmed ~= "" then
            table.insert(out, trimmed)
        end
    end
    return out
end

return {
    tick = function(api: Api)
        local names = splitCsv(api.settings.str("quests", "Cook's Assistant,Dragon Slayer,Lost City"))
        ledger = {}
        for _, qname in ipairs(names) do
            local tab = api.questStatus(qname)
            local tabStr = if tab.ok and tab.status ~= nil then tab.status else "unknown"
            local stageStr = "done"
            local flagCount = 0
            local journalRead = false
            if tabStr ~= "complete" then
                local out = api.questProgress(qname)
                if out.kind == "done" and out.value ~= nil and out.value.row ~= nil then
                    local r = out.value.row
                    stageStr = if r.stage.state == "known" then (r.stage.value or "?") else "unknown"
                    flagCount = #r.flags
                    journalRead = r.journal_read
                end
            end
            table.insert(ledger, {
                name = qname,
                tab = tabStr,
                stage = stageStr,
                flags = flagCount,
                journal = journalRead,
            })
        end
        api.log("Ledger complete for", #ledger, "quests")
        api.stop("Ledger ready")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)"
        ctx:fillRect(10, 10, 310, 36 + #ledger * 20)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#60a5fa"
        ctx:fillText("Multi-Quest Progress Ledger", 20, 28)

        ctx.font = "11px monospace"
        for i, row in ipairs(ledger) do
            local y = 32 + i * 20
            ctx.fillStyle = "#f1f5f9"
            ctx:fillText(row.name, 20, y)
            local tag = string.format("%s [%s f=%d %s]", row.tab, row.stage, row.flags, if row.journal then "J" else "-")
            local ok, m = pcall(function() return ctx:measureText(tag) end)
            local w = if ok and m ~= nil then m.width else #tag * 7
            ctx.fillStyle = if row.tab == "complete" then "#4ade80" else "#fde047"
            ctx:fillText(tag, 310 - w, y)
        end
    end,
    onStop = function(reason: string)
        api.log("Ledger closed:", reason, "rows=" .. tostring(#ledger))
    end,
}
