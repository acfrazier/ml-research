manifest {
    apiVersion = 2,
    name = "Seers Yew Goal Cutter",
    version = "1.0",
    author = "CanopyOps",
    description = "Chop yew trees until reaching a configured Woodcutting level goal.",
    category = "Gathering",
    tags = { "woodcutting", "yew", "goal", "teleport" },
    settings = {
        targetLevel = { type = "number", default = 75, min = 60, max = 99, label = "Target WC level" },
        reserveCasts = { type = "number", default = 5, min = 1, max = 30, label = "Camelot casts" },
    },
    capabilities = {},
}

local summary = "Ready"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local wc = api.stat("woodcutting")
        local goal = api.settings.num("targetLevel", 75)
        if wc ~= nil and wc.base >= goal then
            api.stop("Already at Woodcutting level " .. tostring(wc.base))
        end
        summary = "Chopping yews"
        local outcome = api.gather.run({
            skill = "Woodcutting",
            woodcuttingResources = { "yew" },
            targetPreference = "Best tier",
            tickMethod = "Off",
            location = "Auto",
            radius = 16,
            disposition = "Bank",
            bank = "Seers",
            buyTools = true,
            reserveTeleport = "Camelot Teleport",
            reserveCasts = api.settings.num("reserveCasts", 5),
            allowTeleports = true,
            allowWilderness = false,
            allowDangerZones = true,
            deathPolicy = "Stop",
            maxDeaths = 1,
        })
        if outcome.kind == "done" and outcome.value ~= nil then
            local ended = outcome.value
            if ended["end"] == "blocked" and ended.failure ~= nil then
                summary = "Blocked: " .. ended.failure.code
            elseif ended.counts ~= nil then
                summary = string.format("Deposited %d (%d xp)", ended.counts.deposited, ended.counts.xp)
            else
                summary = ended["end"]
            end
        else
            summary = "Ended: " .. outcome.kind
        end
        api.stop(summary)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(16, 26, 20, 0.8)"
        ctx:fillRect(8, 8, 240, 44)
        ctx.fillStyle = "#b4f090"
        ctx.font = "12px sans-serif"
        ctx:fillText("Yew Goal Cutter: " .. summary, 16, 34)
    end,
    onStop = function(reason: string)
        api.log("Seers Yew Goal Cutter stopped:", reason)
    end,
}
