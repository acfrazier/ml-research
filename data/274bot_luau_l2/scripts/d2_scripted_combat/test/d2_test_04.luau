manifest {
    apiVersion = 2,
    name = "Wilderness Castle Defender",
    version = "1.0.0",
    author = "dave",
    description = "Defends against player attackers with longRange ranged PvP, gear audit, and rival player fallback.",
    category = "Combat",
    tags = { "pvp", "ranged", "wilderness", "defence" },
    settings = {
        rival = { type = "string", default = "carol", label = "Fallback Rival" },
    },
    capabilities = {},
}

local logState = { engagements = 0, lastEnd = "ready" }
local prepped = false

return {
    tick = function(api: Api)
        if not prepped then
            for _, worn in ipairs(api.equipment.items()) do
                if worn.name == "Rune full helm" then
                    api.equipment.remove("Rune full helm")
                end
            end
            if api.inventory.count("Rune scimitar") > 0 then
                api.equipment.wear("Rune scimitar")
            end
            prepped = true
        end
        local _ = api.npcs({ radius = 12 })
        local out = api.combat.fight({
            target = { attackers = "players" },
            style = "ranged",
            rangedMode = "longRange",
            pvp = true,
            prayer = true,
            food = true,
            potions = true,
            retaliate = true,
            budgetTicks = 140,
        })
        logState.engagements += 1
        if out.kind == "done" and out.value and out.value.report then
            logState.lastEnd = out.value.report["end"]
            if logState.lastEnd == "no-target" then
                api.combat.fight({
                    target = { player = api.settings.str("rival", "carol") },
                    style = "ranged",
                    rangedMode = "longRange",
                    pvp = true,
                    food = true,
                })
            end
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(28, 12, 12, 0.8)"
        ctx:fillRect(10, 10, 224, 52)
        ctx.fillStyle = "#ffd0a0"
        ctx.font = "12px sans-serif"
        ctx:fillText("Castle Defender  runs: " .. logState.engagements, 18, 28)
        ctx:fillText("Last: " .. logState.lastEnd, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Castle Defender stopped:", reason, "runs:", logState.engagements)
    end,
}
