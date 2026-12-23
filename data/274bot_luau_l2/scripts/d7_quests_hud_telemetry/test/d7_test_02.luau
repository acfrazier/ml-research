manifest {
    apiVersion = 2,
    name = "Quest Journal Verification Sentinel",
    version = "1.0.0",
    author = "sentinel-qa",
    description = "Audits quest journal_read freshness and completion truth across target quests.",
    category = "Quests",
    tags = { "quests", "journal", "sentinel" },
    settings = {
        primaryQuest = { type = "string", default = "Lost City", label = "Primary quest" },
        secondaryQuest = { type = "string", default = "Cook's Assistant", label = "Secondary quest" },
    },
    capabilities = {},
}

local cards: { { name: string, tab: string, complete: string, stage: string, journal: boolean, flagCount: number } } = {}

local function probeQuest(api: Api, name: string)
    local st = api.questStatus(name)
    local tab = if st.ok and st.status ~= nil then st.status else "unknown"
    local out = api.questProgress(name)
    local complete = "unknown"
    local stage = "unknown"
    local journal = false
    local flags = 0
    if out.kind == "done" and out.value ~= nil and out.value.row ~= nil then
        local r = out.value.row
        complete = r.complete
        stage = if r.stage.state == "known" then (r.stage.value or "?") else "gap"
        journal = r.journal_read
        flags = #r.flags
    end
    table.insert(cards, {
        name = name, tab = tab, complete = complete, stage = stage, journal = journal, flagCount = flags,
    })
end

return {
    tick = function(api: Api)
        cards = {}
        probeQuest(api, api.settings.str("primaryQuest", "Lost City"))
        probeQuest(api, api.settings.str("secondaryQuest", "Cook's Assistant"))
        api.log("Journal sentinel checked", #cards, "quests")
        api.stop("Journal verification done")
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(20, 12)
        ctx:lineTo(286, 12)
        ctx:quadraticCurveTo(296, 12, 296, 22)
        ctx:lineTo(296, 98)
        ctx:quadraticCurveTo(296, 108, 286, 108)
        ctx:lineTo(20, 108)
        ctx:quadraticCurveTo(10, 108, 10, 98)
        ctx:lineTo(10, 22)
        ctx:quadraticCurveTo(10, 12, 20, 12)
        ctx:closePath()
        ctx.fillStyle = "rgba(17, 24, 39, 0.9)"
        ctx:fill()
        ctx:clip()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText("Journal Freshness Sentinel", 20, 30)
        ctx.font = "11px monospace"
        for i, c in ipairs(cards) do
            local y = 34 + i * 28
            ctx.fillStyle = if c.journal then "#4ade80" else "#fbbf24"
            ctx:fillText(string.format("%s [%s] J=%s", c.name, c.tab, tostring(c.journal)), 20, y)
            ctx.fillStyle = "#cbd5e1"
            ctx:fillText(string.format("  stage=%s complete=%s flags=%d", c.stage, c.complete, c.flagCount), 20, y + 13)
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Sentinel stopped:", reason, "audited=" .. tostring(#cards))
    end,
}
