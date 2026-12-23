manifest {
    apiVersion = 2,
    name = "Lumbridge Cows Aggressive",
    version = "1.0.0",
    author = "alice",
    description = "Fights Cows and Cow calves inside the Lumbridge pasture and loots Bones.",
    category = "Combat",
    tags = { "melee", "cows", "beginner" },
    settings = {
        loot_bones = { type = "boolean", default = true, label = "Loot Bones" },
    },
    capabilities = {},
}

local PASTURE = { min_x = 3240, min_z = 3255, max_x = 3265, max_z = 3298, level = 0 }
local kills = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        local out = api.combat.fight({
            target = { npc = { "Cow", "Cow calf" } },
            pick = "nearest",
            notTargetingOthers = true,
            area = PASTURE,
            style = "melee",
            meleeMode = "aggressive",
            food = true,
            retaliate = true,
        })
        if out.kind == "done" and out.value and out.value["end"] == "fought" and out.value.report then
            if out.value.report["end"] == "killed" then
                kills += 1
                api.log("Cow killed, total:", kills)
            end
        end
        if api.settings.bool("loot_bones", true) and api.inventory.free() > 0 then
            local drops = api.ground({ name = "Bones", radius = 6 })
            if #drops > 0 then
                local b = drops[1]
                api.interact.obj(b.tile.x, b.tile.z, b.tile.level, "Take", b.id)
            end
        end
        api.wait()
    end,
}
