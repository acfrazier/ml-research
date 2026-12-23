manifest {
    apiVersion = 2,
    name = "KBD Custom Checkpoint",
    version = "1.0.2",
    author = "dave",
    description = "King Black Dragon neural boss script using a custom .rlg file and lever retry escape.",
    category = "Combat",
    tags = { "boss", "kbd", "wilderness", "neural-combat" },
    settings = {
        checkpoint = { type = "string", default = "models/kbd_antifire_v2.rlg", label = "RLG Checkpoint" },
        max_ticks = { type = "number", default = 280, min = 100, max = 500, label = "Max Ticks" },
    },
    capabilities = {},
}

local KBD_ID = 50
local LEVER_TILE = { x = 2271, z = 4680, level = 0 }
local KBD_STAGE = { x = 2271, z = 4688, level = 0 }
local kills = 0

local function pullEscapeLever(api: Api)
    for _ = 1, 5 do
        api.loc.interact(LEVER_TILE, "Pull")
        api.wait()
    end
end

return {
    tick = function(api: Api)
        local staged = api.walk.near(KBD_STAGE.x, KBD_STAGE.z, KBD_STAGE.level, 2, {
            allow_wilderness = true,
            allowDangerZones = true,
        })
        if not staged.ok then
            api.stop("Could not reach KBD staging tile")
        end
        local res = api.combat.neural({
            policy = api.settings.str("checkpoint", "models/kbd_antifire_v2.rlg"),
            stochastic = false,
            stopOnNpcDead = KBD_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 280)),
            fleeHpPct = 25,
            fleeOutOfPrayer = true,
            emergencyHp = 22,
            lockEquipSwitches = true,
        })
        if res.outcome == "target_npc_dead" then
            kills += 1
            api.log("KBD killed:", kills, "in", res.ticks, "ticks")
        elseif res.outcome == "flee" then
            pullEscapeLever(api)
            api.interface.button(5621)
            api.stop("Pulled KBD escape lever: " .. tostring(res.reason))
        elseif res.outcome == "failed" or res.outcome == "player_dead" then
            api.stop("KBD ended: " .. tostring(res.error or res.outcome))
        end
        api.wait()
    end,
    onStop = function(reason: string)
        api.log("KBD stopped:", reason, "total kills:", kills)
    end,
}
