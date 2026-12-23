manifest {
    apiVersion = 2,
    name = "Desert Camp Mithril Runner",
    version = "1.1",
    author = "SandstoneOps",
    description = "Power-mine mithril and coal in the Desert Mining Camp with full safety telemetry.",
    category = "Gathering",
    tags = { "mining", "desert", "mithril", "telemetry" },
    settings = {
        foodTarget = { type = "number", default = 10, min = 2, max = 20, label = "Shark target", group = "Safety" },
        eatBelow = { type = "number", default = 45, min = 15, max = 85, label = "Eat below HP", group = "Safety" },
        reserveCasts = { type = "number", default = 2, min = 1, max = 10, label = "Lumbridge casts", group = "Safety" },
    },
    capabilities = {},
}

local phase = "Staging"
local xpEarned = 0
local yieldedOre = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        phase = "Mining"
        local outcome = api.gather.run({
            skill = "Mining",
            miningResources = { "mithril", "coal" },
            targetPreference = "Best tier",
            tickMethod = "Off",
            location = "Site",
            site = "mining.desert_mining_camp.underground.n",
            radius = 20,
            disposition = "Power",
            food = "Shark",
            foodTarget = api.settings.num("foodTarget", 10),
            eatBelow = api.settings.num("eatBelow", 45),
            reserveTeleport = "Lumbridge Teleport",
            reserveCasts = api.settings.num("reserveCasts", 2),
            allowTeleports = true,
            allowDangerZones = true,
            allowWilderness = false,
            deathPolicy = "Stop",
            maxDeaths = 1,
        })
        if outcome.kind == "done" and outcome.value ~= nil then
            phase = outcome.value["end"]
            if outcome.value.counts ~= nil then
                xpEarned = outcome.value.counts.xp
                yieldedOre = outcome.value.counts.yielded
            end
        else
            phase = outcome.kind
        end
        api.stop("Desert run ended: " .. phase)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(28, 22, 14, 0.82)"
        ctx:fillRect(8, 8, 240, 56)
        ctx:beginPath()
        ctx:arc(22, 24, 5, 0, math.pi * 2)
        ctx.fillStyle = "#50e080"
        ctx:fill()
        ctx.fillStyle = "#f6d88c"
        ctx.font = "12px sans-serif"
        ctx:fillText("Desert Camp: " .. phase, 34, 28)
        ctx.fillStyle = "#ffffff"
        ctx:fillText(string.format("Ore: %d  XP: %d", yieldedOre, xpEarned), 18, 50)
    end,
}
