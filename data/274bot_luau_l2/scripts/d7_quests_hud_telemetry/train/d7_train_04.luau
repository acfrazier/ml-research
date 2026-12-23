manifest {
    apiVersion = 2,
    name = "Quest Progress Deep Probe",
    version = "1.2.0",
    author = "quest-lab",
    description = "Awaits api.questProgress and paints stage, rule, journal, and flag telemetry.",
    category = "Quests",
    tags = { "quests", "progress", "telemetry" },
    settings = {
        quest = { type = "string", default = "Cook's Assistant", label = "Quest name" },
    },
    capabilities = {},
}

local summary = {
    quest = "none",
    colour = "unknown",
    stageText = "unknown",
    ruleText = "unknown",
    complete = "unknown",
    journal = false,
    flags = {} :: { string },
}

local function formatKnown(k: Known): string
    if k.state == "known" then
        return k.value or ""
    end
    return "gap:" .. (k.gap or "unknown")
end

return {
    tick = function(api: Api)
        local target = api.settings.str("quest", "Cook's Assistant")
        local outcome = api.questProgress(target)
        if outcome.kind ~= "done" or outcome.value == nil then
            api.stop("Progress probe aborted: " .. outcome.kind)
        end
        local ended = outcome.value
        if ended["end"] ~= "done" or ended.row == nil then
            api.stop("Progress refused: " .. (ended.reason or "unknown"))
        end
        local row = ended.row
        summary.quest = row.display
        summary.colour = row.colour
        summary.stageText = formatKnown(row.stage)
        summary.ruleText = formatKnown(row.rule)
        summary.complete = row.complete
        summary.journal = row.journal_read
        summary.flags = {}
        for _, f in ipairs(row.flags) do
            local cnt = if f.count ~= nil then (" x" .. tostring(f.count)) else ""
            table.insert(summary.flags, string.format("%s=%s%s", f.flag, f.truth, cnt))
        end
        api.log("Probe", summary.quest, summary.colour, summary.stageText, "journal=" .. tostring(summary.journal))
        api.stop("Probed " .. summary.quest)
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx.shadowColor = "rgba(0, 0, 0, 0.7)"
        ctx.shadowBlur = 6
        ctx.shadowOffsetX = 2
        ctx.shadowOffsetY = 2
        ctx.fillStyle = "rgba(20, 24, 36, 0.9)"
        ctx:fillRect(12, 12, 260, 124)
        ctx:restore()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#fbbf24"
        ctx:fillText("Quest Probe: " .. summary.quest, 22, 30)
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText("Colour: " .. summary.colour .. " | Done: " .. summary.complete, 22, 48)
        ctx:fillText("Stage: " .. summary.stageText .. " | Rule: " .. summary.ruleText, 22, 66)
        ctx:fillText("Journal read: " .. tostring(summary.journal), 22, 84)
        for i, line in ipairs(summary.flags) do
            if i <= 3 then
                ctx.fillStyle = "#86efac"
                ctx:fillText("- " .. line, 26, 86 + i * 16)
            end
        end
    end,
    onStop = function(reason: string)
        api.log("Deep Probe done:", reason, "flags=" .. tostring(#summary.flags))
    end,
}
