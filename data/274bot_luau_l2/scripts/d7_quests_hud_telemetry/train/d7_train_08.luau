manifest {
    apiVersion = 2,
    name = "Dragon Slayer Readiness Board",
    version = "1.0.0",
    author = "quest-lab",
    description = "Checks Dragon Slayer status, progress, and skill milestones with a clipped progress bar.",
    category = "Quests",
    tags = { "dragon-slayer", "quests", "readiness" },
    settings = {
        minDefence = { type = "number", default = 40, min = 1, max = 99, label = "Target Defence" },
        minCrafting = { type = "number", default = 32, min = 1, max = 99, label = "Target Crafting" },
    },
    capabilities = {},
}

local checks: { { label: string, pass: boolean } } = {}
local questColour = "unknown"
local questStage = "unknown"
local score = 0

return {
    tick = function(api: Api)
        local st = api.questStatus("Dragon Slayer")
        questColour = if st.ok and st.status ~= nil then st.status else "unknown"
        local prog = api.questProgress("Dragon Slayer")
        if prog.kind == "done" and prog.value ~= nil and prog.value.row ~= nil then
            local row = prog.value.row
            questColour = row.colour
            questStage = if row.stage.state == "known" then (row.stage.value or "?") else ("gap:" .. (row.stage.gap or "?"))
        end

        checks = {}
        local reqs = {
            { name = "Defence", min = api.settings.num("minDefence", 40) },
            { name = "Crafting", min = api.settings.num("minCrafting", 32) },
            { name = "Smithing", min = 30 },
            { name = "Mining", min = 40 },
        }
        local passed = 0
        for _, req in ipairs(reqs) do
            local s = api.stat(req.name)
            local ok = s ~= nil and s.base >= req.min
            if ok then passed += 1 end
            table.insert(checks, { label = string.format("%s %d/%d", req.name, if s then s.base else 0, req.min), pass = ok })
        end
        score = passed / #reqs
        api.log("Dragon Slayer readiness:", questColour, questStage, string.format("%d/%d", passed, #reqs))
        api.stop("Readiness checked")
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(20, 12)
        ctx:lineTo(244, 12)
        ctx:quadraticCurveTo(252, 12, 252, 20)
        ctx:lineTo(252, 134)
        ctx:quadraticCurveTo(252, 142, 244, 142)
        ctx:lineTo(20, 142)
        ctx:quadraticCurveTo(12, 142, 12, 134)
        ctx:lineTo(12, 20)
        ctx:quadraticCurveTo(12, 12, 20, 12)
        ctx:closePath()
        ctx.fillStyle = "rgba(17, 24, 39, 0.9)"
        ctx:fill()
        ctx:clip()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#f59e0b"
        ctx:fillText("Dragon Slayer: " .. questColour .. " (" .. questStage .. ")", 22, 32)

        local grad = ctx:createLinearGradient(22, 42, 240, 42)
        grad:addColorStop(0, "#10b981")
        grad:addColorStop(1, "#38bdf8")
        ctx.fillStyle = "#1f2937"
        ctx:fillRect(22, 42, 218, 12)
        ctx.fillStyle = grad
        ctx:fillRect(22, 42, math.floor(218 * score), 12)

        ctx.font = "11px monospace"
        for i, c in ipairs(checks) do
            ctx.fillStyle = if c.pass then "#86efac" else "#fca5a5"
            ctx:fillText((if c.pass then "[OK] " else "[--] ") .. c.label, 22, 56 + i * 18)
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Readiness board finished:", reason, "score=" .. tostring(score))
    end,
}
